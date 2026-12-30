"""Comprehensive tests for fast, reliable remote media library management and transfer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from h3_app.config import RuntimeConfig
from h3_app.jobs import JOBS
from h3_app.layered_images import create_layer_project, layer_project_path
from h3_app.media_catalog import MediaCatalog
from h3_app.media_review import review_path
from h3_app.media_transfer import client as mt_client
from h3_app.provenance import read_score, read_snapshot, write_score, write_snapshot
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.asset_index import AssetIndex
from h3_ui.media.page import MediaPageServices, MediaPageState, install_media_page
from h3_ui.media_console import media_controller
from h3_ui.project_transfer import install_project_transfer_routes

API = "/media/api"


def _make_runtime(root: Path) -> RuntimeConfig:
    outputs = root / "outputs"
    output = root / "output"
    inp = root / "input"
    for folder in (outputs, output, inp):
        folder.mkdir(parents=True, exist_ok=True)
    return RuntimeConfig(
        script_dir=root,
        comfy_dir=root / "comfy",
        comfy_url="http://127.0.0.1:8188",
        outputs_dir=outputs,
        models_config=root / "models.json",
        input_root=inp,
        output_root=output,
    )


def _write_png(path: Path, color=(40, 120, 180), size=(64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")


class _TrackingTestClient(TestClient):
    """TestClient wrapper that counts requests and can inject transient failures."""

    def __init__(self, app: FastAPI, *, log: list[tuple[str, str]], fail_once_paths: set[str] | None = None):
        super().__init__(app)
        self._log = log
        self._fail_once = fail_once_paths if fail_once_paths is not None else set()

    def request(self, method: str, url, *args, **kwargs):
        path = str(url).split("?", 1)[0]
        self._log.append((method.upper(), path))
        for key in list(self._fail_once):
            if path.endswith(key):
                self._fail_once.remove(key)
                import httpx

                return httpx.Response(503, json={"detail": "transient outage"})
        return super().request(method, url, *args, **kwargs)

    def stream(self, method: str, url, *args, **kwargs):
        path = str(url).split("?", 1)[0]
        self._log.append((f"STREAM:{method.upper()}", path))
        return super().stream(method, url, *args, **kwargs)


class RemoteMediaFastTransferAndManageTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)

        # Remote server mounted through install_project_transfer_routes(..., private_workshop=True)
        # to verify the critical Tailscale Private Workshop mount path!
        self.remote_runtime = _make_runtime(self.root / "remote_rt")
        self.remote_store = WorkspaceStore(self.root / "remote_state")
        self.remote_catalog = MediaCatalog(self.remote_store, lambda: self.remote_runtime)
        self.remote_commits = 0

        def on_remote_commit():
            self.remote_commits += 1

        self.remote_app = FastAPI()
        install_project_transfer_routes(
            self.remote_app,
            store=self.remote_store,
            runtime_config=lambda: self.remote_runtime,
            on_imported=on_remote_commit,
            private_workshop=True,
        )

        # Local server backed by a REAL MediaController + MediaCatalog (tests direct atomic install & dedup!)
        self.local_runtime = _make_runtime(self.root / "local_rt")
        self.local_store = JOBS.store = WorkspaceStore(self.root / "local_state")
        self.local_catalog = MediaCatalog(self.local_store, lambda: self.local_runtime)
        self.local_controller = media_controller(self.local_runtime)
        self.local_index = AssetIndex(
            self.local_store,
            self.local_controller.list_media_paths,
            catalog=self.local_catalog,
        )
        self.local_pages = MediaPageState(
            MediaPageServices(controller=self.local_controller, index=lambda: self.local_index, enhance=False)
        )
        self.local_app = FastAPI()
        install_owner_cookie(self.local_app, self.local_store)
        install_media_page(self.local_app, self.local_pages)
        self.client = TestClient(self.local_app)

        self.req_log: list[tuple[str, str]] = []
        self.fail_once: set[str] = set()

    def _patch_remote(self):
        remote_app = self.remote_app
        log = self.req_log
        fail_once = self.fail_once

        def factory(*args, **kwargs):
            return _TrackingTestClient(remote_app, log=log, fail_once_paths=fail_once)

        return patch("h3_ui.media.remote_routes.httpx.Client", side_effect=factory)

    def _wait_transfer(self):
        for _ in range(250):
            runs = self.client.get(f"{API}/run").json()["runs"]
            run = runs.get("transfer")
            if run and not run["active"]:
                return run
            time.sleep(0.02)
        self.fail("Remote transfer run did not finish in time")

    def _seed_remote_item(self, name: str, data: bytes | None = None, *, family="FLUX 3", tags=(), favorite=False,
                          prompt="", review=None, score="", layered=False) -> Path:
        path = self.remote_runtime.outputs_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if data is not None:
            path.write_bytes(data)
        else:
            _write_png(path, (180, 90, 50))
        if prompt or family:
            write_snapshot(path, {"family": family, "settings": {"prompt": prompt}}, record_job=False)
        if review:
            review_path(path).write_text(json.dumps(review), encoding="utf-8")
        if score:
            write_score(path, score)
        if layered:
            plate = self.root / f"plate_{name}"
            Image.new("RGBA", (64, 64), (20, 200, 140, 255)).save(plate)
            create_layer_project(path, [plate], (64, 64))
        self.remote_catalog.register(path, {"family": family})
        if tags or favorite:
            with self.remote_store.connect() as db:
                row = db.execute("SELECT id FROM assets WHERE path=?", (str(path.resolve()),)).fetchone()
                self.remote_store.annotate(row["id"], tags=list(tags), favorite=favorite)
        return path

    def _seed_local_item(self, name: str, data: bytes | None = None, *, family="MiniMax H3", tags=(), favorite=False,
                         prompt="", review=None, score="", layered=False) -> Path:
        path = self.local_runtime.outputs_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if data is not None:
            path.write_bytes(data)
        else:
            _write_png(path, (60, 150, 210))
        if prompt or family:
            write_snapshot(path, {"family": family, "settings": {"prompt": prompt}}, record_job=False)
        if review:
            review_path(path).write_text(json.dumps(review), encoding="utf-8")
        if score:
            write_score(path, score)
        if layered:
            plate = self.root / f"local_plate_{name}"
            Image.new("RGBA", (64, 64), (220, 80, 100, 255)).save(plate)
            create_layer_project(path, [plate], (64, 64))
        self.local_catalog.register(path, {"family": family})
        if tags or favorite:
            with self.local_store.connect() as db:
                row = db.execute("SELECT id FROM assets WHERE path=?", (str(path.resolve()),)).fetchone()
                self.local_store.annotate(row["id"], tags=list(tags), favorite=favorite)
        return path

    def test_private_workshop_mounts_media_transfer_v2_capabilities(self):
        with self._patch_remote():
            res = self.client.post(f"{API}/remote/connect", json={"url": "https://workshop.ts.net"})
            self.assertEqual(res.status_code, 200, res.text)
            remote = res.json()["remote"]
            self.assertTrue(remote["private_workshop"])
            self.assertTrue(remote["manage"])
            self.assertEqual(remote["capabilities"]["schema_version"], 2)
            self.assertTrue(remote["capabilities"]["chunked_upload"])
            self.assertTrue(remote["capabilities"]["batch_check"])
            self.assertTrue(remote["capabilities"]["batch_commit"])
            self.assertTrue(remote["capabilities"]["scan"])

    def test_remote_library_management_annotate_batch_delete_and_scan(self):
        img1 = self._seed_remote_item("hero_01.png", tags=["alpha"], favorite=False, prompt="sunset bridge")
        img2 = self._seed_remote_item("hero_02.png", tags=["beta"], favorite=False, prompt="misty harbor")
        vid1 = self._seed_remote_item("cut_01.mp4", b"fake-mp4-video-stream", family="MiniMax H3")
        # Create an untracked file on remote disk to verify remote scan discovers it!
        untracked = self.remote_runtime.outputs_dir / "external_clip.wav"
        untracked.write_bytes(b"RIFF0000WAVEexternal")

        with self._patch_remote():
            self.assertEqual(self.client.post(f"{API}/remote/connect", json={"url": "https://remote.test"}).status_code, 200)

            # Single-item remote star + tags
            ann = self.client.post(
                f"{API}/remote/annotate",
                json={"mode": "Image", "path": str(img1), "tags": "alpha, hero, golden", "favorite": True},
            )
            self.assertEqual(ann.status_code, 200, ann.text)
            self.assertTrue(ann.json()["favorite"])
            self.assertEqual(ann.json()["tags"], "alpha, golden, hero")
            self.assertGreaterEqual(self.remote_commits, 1)

            # Batch remote annotate (add_tags + star, then remove_tags)
            batch_ann = self.client.post(
                f"{API}/remote/annotate",
                json={
                    "items": [
                        {"mode": "Image", "path": str(img1)},
                        {"mode": "Image", "path": str(img2)},
                    ],
                    "add_tags": "batch-tag, keeper",
                    "favorite": True,
                },
            )
            self.assertEqual(batch_ann.status_code, 200, batch_ann.text)
            self.assertEqual(len(batch_ann.json()["updated"]), 2)
            det2 = self.client.get(f"{API}/remote/item", params={"mode": "Image", "path": str(img2)}).json()
            self.assertTrue(det2["favorite"])
            self.assertIn("batch-tag", det2["tags"])

            # Remote delete (protected job check + real deletion + sidecar cleanup)
            with patch.object(JOBS, "references_path", side_effect=lambda p: Path(p).resolve() == vid1.resolve()):
                del_res = self.client.post(
                    f"{API}/remote/delete",
                    json={
                        "items": [
                            {"mode": "Image", "path": str(img2)},
                            {"mode": "Video", "path": str(vid1)},
                        ]
                    },
                )
            self.assertEqual(del_res.status_code, 200, del_res.text)
            del_data = del_res.json()
            self.assertEqual(len(del_data["deleted"]), 1)
            self.assertEqual(len(del_data["protected"]), 1)
            self.assertFalse(img2.exists())
            self.assertTrue(vid1.exists())

            # Remote historical scan discovers untracked audio file
            scan_start = self.client.post(f"{API}/remote/scan")
            self.assertEqual(scan_start.status_code, 200, scan_start.text)
            for _ in range(100):
                st = self.client.get(f"{API}/remote/scan").json()
                if not st.get("active"):
                    break
                time.sleep(0.02)
            self.assertFalse(st["active"])
            self.assertIsNone(st.get("error"))
            after_items = self.client.get(f"{API}/remote/items", params={"mode": "Audio"}).json()["items"]
            self.assertEqual([it["name"] for it in after_items], ["external_clip.wav"])

    def test_thumb_lru_cache_304_and_offset_pagination(self):
        for i in range(5):
            self._seed_remote_item(f"frame_{i:02d}.png")

        with self._patch_remote():
            self.client.post(f"{API}/remote/connect", json={"url": "https://remote.test"})

            # Offset pagination
            page1 = self.client.get(f"{API}/remote/items", params={"mode": "Image", "limit": 2, "offset": 0}).json()
            page2 = self.client.get(f"{API}/remote/items", params={"mode": "Image", "limit": 2, "offset": 2}).json()
            self.assertEqual(len(page1["items"]), 2)
            self.assertEqual(len(page2["items"]), 2)
            self.assertTrue(page1["more"])
            self.assertTrue(page2["more"])
            self.assertTrue({i["name"] for i in page1["items"]}.isdisjoint({i["name"] for i in page2["items"]}))

            # Thumb LRU cache + immutable cache header + conditional 304
            thumb_url = page1["items"][0]["thumb"]
            self.req_log.clear()
            r1 = self.client.get(thumb_url)
            self.assertEqual(r1.status_code, 200)
            self.assertIn("immutable", r1.headers.get("cache-control", ""))
            etag = r1.headers.get("etag")
            self.assertTrue(etag)
            upstream_thumb_calls_1 = sum(1 for _, p in self.req_log if p.endswith("/thumb"))
            self.assertEqual(upstream_thumb_calls_1, 1)

            # Second request served from proxy ThumbCache (0 additional upstream calls!)
            r2 = self.client.get(thumb_url)
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.content, r1.content)
            upstream_thumb_calls_2 = sum(1 for _, p in self.req_log if p.endswith("/thumb"))
            self.assertEqual(upstream_thumb_calls_2, 1)

            # Conditional If-None-Match returns 304 Not Modified without hitting remote
            r3 = self.client.get(thumb_url, headers={"If-None-Match": etag})
            self.assertEqual(r3.status_code, 304)
            self.assertEqual(sum(1 for _, p in self.req_log if p.endswith("/thumb")), 1)

    def test_pull_and_push_dedup_sidecars_and_single_batch_commit(self):
        # Seed remote items with snapshot, review, score, and layered .ora project
        r_layered = self._seed_remote_item(
            "layered_poster.png",
            tags=["poster", "layered"],
            favorite=True,
            prompt="art deco neon theater",
            review={"status": "done", "score": 92, "label": "Strong"},
            layered=True,
        )
        r_song = self._seed_remote_item(
            "ballad.wav",
            b"RIFF1234WAVEballad-audio-bytes",
            family="YuE2",
            tags=["acoustic"],
            score="X:1\nT:Ballad\nK:C\nCDEF|",
        )

        with self._patch_remote():
            self.client.post(f"{API}/remote/connect", json={"url": "https://remote.test"})

            # 1) Pull batch (remote -> local) preserving sidecars & .ora
            items = [{"mode": "Image", "path": str(r_layered), "name": r_layered.name},
                     {"mode": "Audio", "path": str(r_song), "name": r_song.name}]
            self.assertEqual(self.client.post(f"{API}/remote/pull", json={"items": items, "conflict": "skip"}).status_code, 200)
            run1 = self._wait_transfer()
            self.assertIsNone(run1["error"])
            self.assertEqual(run1["summary"]["done"], 2)
            self.assertEqual(run1["progress"], 1.0)

            local_imgs = self.local_controller.list_media_paths("Image")
            local_auds = self.local_controller.list_media_paths("Audio")
            self.assertEqual(len(local_imgs), 1)
            self.assertEqual(len(local_auds), 1)
            self.assertTrue(layer_project_path(local_imgs[0].resolve()).is_file())
            self.assertTrue(review_path(local_imgs[0]).is_file())
            self.assertEqual(read_score(local_auds[0]), "X:1\nT:Ballad\nK:C\nCDEF|")

            # 2) Pull the exact same batch again with conflict="skip" -> 0 bytes downloaded, 2 skipped!
            self.req_log.clear()
            self.client.post(f"{API}/remote/pull", json={"items": items, "conflict": "skip"})
            run2 = self._wait_transfer()
            self.assertIsNone(run2["error"])
            self.assertEqual(run2["summary"]["skipped"], 2)
            self.assertEqual(run2["summary"]["done"], 0)
            file_downloads = [p for m, p in self.req_log if p.endswith("/file")]
            self.assertEqual(file_downloads, [])

            # 3) Seed 3 new local items and Push batch -> single remote commit!
            l1 = self._seed_local_item("shot_a.mp4", b"video-a-0001", tags=["scene1"], favorite=True)
            l2 = self._seed_local_item("shot_b.mp4", b"video-b-0002", tags=["scene2"])
            l3 = self._seed_local_item("shot_c.mp4", b"video-c-0003", tags=["scene3"])
            self.remote_commits = 0
            push_items = [{"mode": "Video", "path": str(p)} for p in (l1, l2, l3)]
            self.assertEqual(
                self.client.post(f"{API}/remote/push", json={"items": push_items, "conflict": "skip"}).status_code,
                200,
            )
            push1 = self._wait_transfer()
            self.assertIsNone(push1["error"])
            self.assertEqual(push1["summary"]["done"], 3)
            # Single batch commit instead of 3 individual commits!
            self.assertEqual(self.remote_commits, 1)

            # 4) Push the exact same 3 items again with conflict="skip" -> 0 uploaded, 3 skipped, 0 commits!
            self.remote_commits = 0
            self.req_log.clear()
            self.client.post(f"{API}/remote/push", json={"items": push_items, "conflict": "skip"})
            push2 = self._wait_transfer()
            self.assertIsNone(push2["error"])
            self.assertEqual(push2["summary"]["skipped"], 3)
            self.assertEqual(push2["summary"]["done"], 0)
            self.assertEqual(self.remote_commits, 0)
            self.assertEqual([p for _, p in self.req_log if p.endswith("/import") or "/upload/" in p], [])

            # 5) Push with conflict="overwrite" after changing local tags -> metadata synced without re-uploading bytes!
            row_l1 = self.local_pages.asset_row(l1)
            self.local_store.annotate(row_l1["id"], tags=["scene1", "approved"], favorite=False)
            self.req_log.clear()
            self.client.post(f"{API}/remote/push", json={"items": [{"mode": "Video", "path": str(l1)}], "conflict": "overwrite"})
            push3 = self._wait_transfer()
            self.assertIsNone(push3["error"])
            self.assertEqual(push3["summary"]["done"], 1)
            # Verified via /annotate sync rather than re-uploading /import!
            self.assertTrue(any(p.endswith("/annotate") for _, p in self.req_log))
            self.assertFalse(any(p.endswith("/import") for _, p in self.req_log))

    def test_parallel_chunked_upload_and_parallel_range_download_with_retries(self):
        # Use 256 KiB payload with lowered thresholds (64 KiB) to exercise parallel chunked upload
        # AND parallel HTTP Range tail downloads end-to-end!
        big_payload = bytes((i * 37 + (i >> 8)) & 0xFF for i in range(256 * 1024))
        expected_sha = hashlib.sha256(big_payload).hexdigest()

        local_big = self._seed_local_item("big_cut.mp4", big_payload, tags=["4k"], favorite=True)

        with (
            self._patch_remote(),
            patch.object(mt_client, "PARALLEL_RANGE_MIN_BYTES", 64 * 1024),
            patch.object(mt_client, "RANGE_FIRST_BYTES", 32 * 1024),
            patch.object(mt_client, "UPLOAD_PART_BYTES", 48 * 1024),
            patch.object(mt_client, "IO_CHUNK_BYTES", 64 * 1024),
            patch("h3_ui.media.transfer_routes.UPLOAD_PART_BYTES", 48 * 1024),
        ):
            self.client.post(f"{API}/remote/connect", json={"url": "https://remote.test"})

            # Push big file -> must use /upload/init, multiple /upload/part, /upload/complete
            self.req_log.clear()
            self.client.post(f"{API}/remote/push", json={"items": [{"mode": "Video", "path": str(local_big)}], "conflict": "rename"})
            push_run = self._wait_transfer()
            self.assertIsNone(push_run["error"])
            self.assertEqual(push_run["summary"]["done"], 1)
            part_puts = [p for m, p in self.req_log if m == "PUT" and p.endswith("/upload/part")]
            self.assertGreaterEqual(len(part_puts), 4)
            self.assertTrue(any(p.endswith("/upload/complete") for _, p in self.req_log))

            # Verify remote file content matches exact SHA-256
            remote_vids = self.client.get(f"{API}/remote/items", params={"mode": "Video"}).json()["items"]
            self.assertEqual(len(remote_vids), 1)
            remote_path = Path(remote_vids[0]["path"])
            self.assertEqual(hashlib.sha256(remote_path.read_bytes()).hexdigest(), expected_sha)

            # Pull big file back with conflict="rename" -> must exercise parallel 206 Range slices!
            self.req_log.clear()
            self.client.post(
                f"{API}/remote/pull",
                json={"items": [{"mode": "Video", "path": str(remote_path), "name": remote_path.name}], "conflict": "rename"},
            )
            pull_run = self._wait_transfer()
            self.assertIsNone(pull_run["error"])
            self.assertEqual(pull_run["summary"]["done"], 1)
            stream_gets = [p for m, p in self.req_log if m == "STREAM:GET" and p.endswith("/file")]
            self.assertGreaterEqual(len(stream_gets), 3)
            imported_path = Path(pull_run["result"])
            self.assertEqual(hashlib.sha256(imported_path.read_bytes()).hexdigest(), expected_sha)

            # Transient 503 on /items automatically retries and succeeds!
            self.fail_once.add("/items")
            res = self.client.get(f"{API}/remote/items", params={"mode": "Video"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(len(res.json()["items"]), 1)

    def test_sha256_mismatch_rejected_cleanly(self):
        remote_client = TestClient(self.remote_app)
        bad_sha = "0" * 64
        res = remote_client.post(
            "/api/media/transfer/import",
            data={"filename": "bad.mp4", "mode": "Video", "sha256": bad_sha},
            files={"file": ("bad.mp4", b"actual-bytes", "video/mp4")},
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("integrity", res.json()["detail"].lower())
        imports_dir = self.remote_runtime.outputs_dir / "imports"
        media_files = [p for p in imports_dir.glob("*.mp4")] if imports_dir.exists() else []
        self.assertEqual(media_files, [])

    def test_local_batch_annotate_and_batch_delete(self):
        p1 = self._seed_local_item("loc_1.png", tags=["a"])
        p2 = self._seed_local_item("loc_2.png", tags=["b"])

        res = self.client.post(
            f"{API}/annotate-batch",
            json={
                "items": [{"mode": "Image", "path": str(p1)}, {"mode": "Image", "path": str(p2)}],
                "add_tags": "batch, keep",
                "favorite": True,
            },
        )
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(len(res.json()["updated"]), 2)
        d1 = self.client.get(f"{API}/item", params={"mode": "Image", "path": str(p1)}).json()
        self.assertTrue(d1["favorite"])
        self.assertIn("keep", d1["tags"])

        del_res = self.client.post(
            f"{API}/delete-batch",
            json={"items": [{"mode": "Image", "path": str(p1)}, {"mode": "Image", "path": str(p2)}]},
        )
        self.assertEqual(del_res.status_code, 200, del_res.text)
        self.assertEqual(len(del_res.json()["deleted"]), 2)
        self.assertFalse(p1.exists())
        self.assertFalse(p2.exists())

    def test_legacy_v1_remote_server_fallback(self):
        """A legacy v1 remote (no /meta-batch, /check, /upload/init, /commit, or manage) still browses, pulls, and pushes."""
        from fastapi.responses import FileResponse, JSONResponse

        v1_dir = self.root / "legacy_v1"
        v1_dir.mkdir(parents=True, exist_ok=True)
        v1_file = v1_dir / "legacy.png"
        _write_png(v1_file, (90, 90, 200))
        received_uploads: list[str] = []

        v1_app = FastAPI()

        @v1_app.get("/api/media/transfer/info")
        def v1_info():
            return {"app": "Legacy Studio", "schema_version": 1, "push": True, "counts": {"Video": 0, "Image": 1, "Audio": 0}}

        @v1_app.get("/api/media/transfer/items")
        def v1_items():
            return {
                "items": [{
                    "path": str(v1_file),
                    "mode": "Image",
                    "name": v1_file.name,
                    "caption": "Legacy · legacy.png",
                    "favorite": False,
                    "asset_id": "v1-asset",
                    "engine": "Legacy",
                    "tags": ["old"],
                    "thumb_name": "",
                    "thumb_v": "",
                }],
                "total": 1,
                "more": False,
                "status": "1 matching remote image",
                "counts": {"Video": 0, "Image": 1, "Audio": 0},
                "engines": ["Legacy"],
                "engine": "",
            }

        @v1_app.get("/api/media/transfer/snapshot")
        def v1_snap(mode: str, path: str):
            return {"snapshot": {"family": "Legacy", "settings": {"prompt": "legacy prompt"}}, "tags": ["old"], "favorite": True}

        @v1_app.get("/api/media/transfer/file")
        def v1_read(mode: str, path: str):
            return FileResponse(v1_file)

        @v1_app.post("/api/media/transfer/import")
        async def v1_import():
            received_uploads.append("imported")
            return JSONResponse({"ok": True, "name": "pushed.png", "mode": "Image", "path": "/v1/pushed.png"})

        with patch("h3_ui.media.remote_routes.httpx.Client", side_effect=lambda *a, **kw: TestClient(v1_app)):
            conn = self.client.post(f"{API}/remote/connect", json={"url": "https://legacy.example"})
            self.assertEqual(conn.status_code, 200, conn.text)
            self.assertFalse(conn.json()["remote"]["manage"])
            self.assertEqual(conn.json()["remote"]["capabilities"]["schema_version"], 1)

            # Remote management refused cleanly with upgrade message
            ann_err = self.client.post(f"{API}/remote/annotate", json={"mode": "Image", "path": str(v1_file), "favorite": True})
            self.assertEqual(ann_err.status_code, 400)
            del_err = self.client.post(f"{API}/remote/delete", json={"items": [{"mode": "Image", "path": str(v1_file)}]})
            self.assertEqual(del_err.status_code, 400)

            # Pull falls back to /snapshot + /file
            self.client.post(f"{API}/remote/pull", json={"items": [{"mode": "Image", "path": str(v1_file), "name": v1_file.name}]})
            pull_run = self._wait_transfer()
            self.assertIsNone(pull_run["error"])
            self.assertEqual(pull_run["summary"]["done"], 1)
            self.assertEqual((read_snapshot(Path(pull_run["result"])) or {}).get("settings", {}).get("prompt"), "legacy prompt")

            # Push falls back to /import
            loc = self._seed_local_item("to_legacy.png")
            self.client.post(f"{API}/remote/push", json={"items": [{"mode": "Image", "path": str(loc)}]})
            push_run = self._wait_transfer()
            self.assertIsNone(push_run["error"])
            self.assertEqual(len(received_uploads), 1)


if __name__ == "__main__":
    unittest.main()
