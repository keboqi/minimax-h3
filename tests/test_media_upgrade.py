"""Tests for Media All-view, mixed batch downloads, and remote media browse/pull/push."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
from PIL import Image

from h3_app.config import RuntimeConfig
from h3_app.jobs import JOBS
from h3_app.media_catalog import MediaCatalog
from h3_app.project_transfer.tailscale import Peer
from h3_app.provenance import read_snapshot, write_snapshot
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.asset_index import AssetIndex
from h3_ui.media.page import MediaPageServices, MediaPageState, install_media_page
from h3_ui.media.transfer_routes import install_media_transfer_routes

from tests.test_media_page import FakeController, FakeIndex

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


def _write_png(path: Path, color=(20, 140, 110)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path, format="PNG")


class MediaAllViewTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        self.controller = FakeController(self.root / "library")
        self.index = FakeIndex(self.controller)
        self.pages = MediaPageState(MediaPageServices(controller=self.controller, index=lambda: self.index, enhance=True))
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_media_page(app, self.pages)
        self.client = TestClient(app)

    def test_boot_includes_all_kind_and_tailscale_flag(self):
        res = self.client.get(f"{API}/boot")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["kinds"], ["All", "Video", "Image", "Audio"])
        self.assertIn("tailscale", data)
        self.assertIsNone(data["remote"])

    def test_items_all_lists_all_media_types_with_per_item_mode(self):
        vid = self.controller.add("Video", "clip.mp4", b"video-bytes")
        img = self.controller.add("Image", "frame.png", b"image-bytes")
        aud = self.controller.add("Audio", "track.wav", b"audio-bytes")
        res = self.client.get(f"{API}/items", params={"mode": "All"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        by_name = {item["name"]: item for item in data["items"]}
        self.assertEqual(set(by_name), {"clip.mp4", "frame.png", "track.wav"})
        self.assertEqual(by_name["clip.mp4"]["mode"], "Video")
        self.assertEqual(by_name["frame.png"]["mode"], "Image")
        self.assertEqual(by_name["track.wav"]["mode"], "Audio")
        self.assertEqual(data["counts"], {"Video": 1, "Image": 1, "Audio": 1})
        self.assertEqual(data["engines"], ["FLUX 3", "MiniMax H3"])

        # Inspecting with mode=All resolves concrete mode automatically.
        item_res = self.client.get(f"{API}/item", params={"mode": "All", "path": str(img)})
        self.assertEqual(item_res.status_code, 200)
        self.assertEqual(item_res.json()["mode"], "Image")

        # Mixed batch ZIP download across Video, Image, Audio works.
        zip_res = self.client.post(
            f"{API}/download-batch",
            json={
                "mode": "All",
                "items": [
                    {"mode": "Video", "path": str(vid)},
                    {"mode": "Image", "path": str(img)},
                    {"mode": "Audio", "path": str(aud)},
                ],
            },
        )
        self.assertEqual(zip_res.status_code, 200)
        with ZipFile(BytesIO(zip_res.content)) as zf:
            names = sorted(zf.namelist())
            self.assertEqual(len(names), 3)
            self.assertTrue(any(n.endswith("clip.mp4") for n in names))
            self.assertTrue(any(n.endswith("frame.png") for n in names))
            self.assertTrue(any(n.endswith("track.wav") for n in names))

    def test_workspace_store_catalog_page_supports_all_kind(self):
        runtime = _make_runtime(self.root / "real_rt")
        catalog = MediaCatalog(self.store, lambda: runtime)
        img = runtime.outputs_dir / "photo.png"
        _write_png(img)
        aud = runtime.outputs_dir / "song.wav"
        aud.write_bytes(b"RIFF....WAVE")
        catalog.register(img, {"family": "FLUX 3"})
        catalog.register(aud, {"family": "Music 3"})

        index = AssetIndex(self.store, lambda _m: [], catalog=catalog)
        inv = index.inventory("All", limit=20)
        self.assertEqual(inv.total, 2)
        self.assertEqual({Path(p).name for p in inv.paths}, {"photo.png", "song.wav"})


class RemoteMediaIntegrationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)

        # Remote server (Workshop / Studio)
        self.remote_runtime = _make_runtime(self.root / "remote_rt")
        self.remote_store = WorkspaceStore(self.root / "remote_state")
        self.remote_catalog = MediaCatalog(self.remote_store, lambda: self.remote_runtime)
        self.remote_committed = 0

        def on_remote_imported():
            self.remote_committed += 1

        self.remote_app = FastAPI()
        install_media_transfer_routes(
            self.remote_app,
            store=self.remote_store,
            runtime_config=lambda: self.remote_runtime,
            on_imported=on_remote_imported,
            private_workshop=True,
        )

        # Seed remote media (Image + Audio) with snapshot, tags, favorite
        self.remote_img = self.remote_runtime.outputs_dir / "remote_hero.png"
        _write_png(self.remote_img, (200, 80, 40))
        write_snapshot(self.remote_img, {"family": "FLUX 3", "settings": {"prompt": "crimson sunrise"}}, record_job=False)
        self.remote_catalog.register(self.remote_img, {"family": "FLUX 3"})
        with self.remote_store.connect() as db:
            row = db.execute("SELECT id FROM assets WHERE path=?", (str(self.remote_img.resolve()),)).fetchone()
            self.remote_store.annotate(row["id"], tags=["hero", "sunrise"], favorite=True)

        self.remote_aud = self.remote_runtime.outputs_dir / "remote_theme.wav"
        self.remote_aud.write_bytes(b"RIFF0000WAVEfmt-audio-data")
        self.remote_catalog.register(self.remote_aud, {"family": "Music 3"})

        # Local server
        self.local_store = JOBS.store = WorkspaceStore(self.root / "local_state")
        self.local_controller = FakeController(self.root / "local_library")
        self.local_index = FakeIndex(self.local_controller)
        self.local_pages = MediaPageState(
            MediaPageServices(controller=self.local_controller, index=lambda: self.local_index, enhance=False)
        )
        self.local_app = FastAPI()
        install_owner_cookie(self.local_app, self.local_store)
        install_media_page(self.local_app, self.local_pages)
        self.client = TestClient(self.local_app)

    def _patch_httpx_to_remote(self):
        remote_app = self.remote_app

        def fake_client(*args, **kwargs):
            return TestClient(remote_app)

        return patch("h3_ui.media.remote_routes.httpx.Client", side_effect=fake_client)

    def _wait_transfer(self):
        for _ in range(100):
            runs = self.client.get(f"{API}/run").json()["runs"]
            run = runs.get("transfer")
            if run and not run["active"]:
                return run
            time.sleep(0.02)
        self.fail("Remote transfer run did not finish in time")

    def test_connect_url_browse_view_only_and_batch_download_zip(self):
        with self._patch_httpx_to_remote():
            conn = self.client.post(f"{API}/remote/connect", json={"url": "https://remote.example"})
            self.assertEqual(conn.status_code, 200)
            remote = conn.json()["remote"]
            self.assertEqual(remote["kind"], "url")
            self.assertEqual(remote["counts"], {"Video": 0, "Image": 1, "Audio": 1})

            # Browse remote media in All view
            listed = self.client.get(f"{API}/remote/items", params={"mode": "All"})
            self.assertEqual(listed.status_code, 200)
            items = listed.json()["items"]
            self.assertEqual({it["name"] for it in items}, {"remote_hero.png", "remote_theme.wav"})
            img_entry = next(it for it in items if it["name"] == "remote_hero.png")
            self.assertTrue(img_entry["remote"])
            self.assertTrue(img_entry["thumb"].startswith(f"{API}/remote/thumb?"))

            # Inspect remote item
            detail = self.client.get(f"{API}/remote/item", params={"mode": "Image", "path": img_entry["path"]})
            self.assertEqual(detail.status_code, 200)
            desc = detail.json()
            self.assertTrue(desc["remote"])
            self.assertEqual(desc["prompt"], "crimson sunrise")
            self.assertEqual(desc["tags"], "hero, sunrise")
            self.assertTrue(desc["favorite"])

            # Stream remote thumbnail & file (with Range header)
            thumb_res = self.client.get(img_entry["thumb"])
            self.assertEqual(thumb_res.status_code, 200)
            file_res = self.client.get(desc["url"], headers={"Range": "bytes=0-15"})
            self.assertIn(file_res.status_code, (200, 206))
            self.assertEqual(len(file_res.content), 16 if file_res.status_code == 206 else self.remote_img.stat().st_size)

            # Remote batch ZIP download across mixed media types
            zip_res = self.client.post(
                f"{API}/remote/download-batch",
                json={"items": [{"mode": it["mode"], "path": it["path"], "name": it["name"]} for it in items]},
            )
            self.assertEqual(zip_res.status_code, 200)
            with ZipFile(BytesIO(zip_res.content)) as zf:
                self.assertEqual(len(zf.namelist()), 2)

            # Disconnect
            disc = self.client.post(f"{API}/remote/disconnect")
            self.assertEqual(disc.status_code, 200)
            self.assertIsNone(disc.json()["remote"])
            after = self.client.get(f"{API}/remote/items", params={"mode": "All"})
            self.assertEqual(after.status_code, 400)

    def test_connect_tailscale_pull_and_push_batches(self):
        fake_peer = Peer(id="peer-1", name="my-workshop", url="http://my-workshop.ts.net:17680", direct=True)
        with (
            self._patch_httpx_to_remote(),
            patch("h3_ui.media.remote_routes.tailscale.client_enabled", return_value=True),
            patch("h3_ui.media.remote_routes.tailscale.peer_target", return_value=(fake_peer, "socks5://127.0.0.1:9999")),
        ):
            conn = self.client.post(f"{API}/remote/connect", json={"peer_id": "peer-1"})
            self.assertEqual(conn.status_code, 200)
            self.assertEqual(conn.json()["remote"]["kind"], "tailscale")
            self.assertEqual(conn.json()["remote"]["label"], "my-workshop")

            # Batch Pull (Remote -> Local)
            listed = self.client.get(f"{API}/remote/items", params={"mode": "All"}).json()["items"]
            pull_res = self.client.post(
                f"{API}/remote/pull",
                json={"items": [{"mode": it["mode"], "path": it["path"], "name": it["name"]} for it in listed]},
            )
            self.assertEqual(pull_res.status_code, 200)
            pull_run = self._wait_transfer()
            self.assertIsNone(pull_run["error"])
            self.assertIn("Imported 2 items from my-workshop", pull_run["status"])
            imported_imgs = [p for p in self.local_controller.list_media_paths("Image") if p.suffix.lower() == ".png"]
            imported_auds = [p for p in self.local_controller.list_media_paths("Audio") if p.suffix.lower() == ".wav"]
            self.assertEqual(len(imported_imgs), 1)
            self.assertEqual(len(imported_auds), 1)
            imported_img = imported_imgs[0]
            self.assertEqual((read_snapshot(imported_img) or {}).get("settings", {}).get("prompt"), "crimson sunrise")

            # Batch Push (Local -> Remote)
            local_vid = self.local_controller.add("Video", "local_cut.mp4", b"local-video-payload")
            write_snapshot(local_vid, {"family": "MiniMax H3", "settings": {"prompt": "orbital launch"}}, record_job=False)
            self.local_store.index_assets([(local_vid, "Video", {"family": "MiniMax H3"})])
            row = self.local_pages.asset_row(local_vid)
            self.local_store.annotate(row["id"], tags=["launch"], favorite=True)

            push_res = self.client.post(
                f"{API}/remote/push",
                json={"items": [{"mode": "Video", "path": str(local_vid)}]},
            )
            self.assertEqual(push_res.status_code, 200)
            push_run = self._wait_transfer()
            self.assertIsNone(push_run["error"])
            self.assertIn("Pushed 1 item to my-workshop", push_run["status"])
            self.assertEqual(self.remote_committed, 1)

            # Verify pushed video now appears on remote with snapshot, tags, and favorite!
            after_items = self.client.get(f"{API}/remote/items", params={"mode": "Video"}).json()["items"]
            self.assertEqual(len(after_items), 1)
            pushed_entry = after_items[0]
            self.assertEqual(pushed_entry["tags"], ["launch"])
            self.assertTrue(pushed_entry["favorite"])
            pushed_detail = self.client.get(
                f"{API}/remote/item",
                params={"mode": "Video", "path": pushed_entry["path"]},
            ).json()
            self.assertEqual(pushed_detail["prompt"], "orbital launch")


if __name__ == "__main__":
    unittest.main()
