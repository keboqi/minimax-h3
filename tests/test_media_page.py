"""The Media page's JSON API: browsing, the selected item, annotations, deletion, import, Set as and enhancement."""

from io import BytesIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch
import uuid
from zipfile import ZipFile

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

import h3_models as models
from h3_app import catalog
from h3_app.catalog import LAYER_DECOMPOSITION, LAYER_STAGING
from h3_app.errors import H3Error
from h3_app.jobs import JOBS, check_cancelled
from h3_app.layered_images import create_layer_project
from h3_app.workflows.ming_layers import build_ming_layers_graph
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.job_admission import require_owner
from h3_ui.job_bindings import owned_generation
from h3_ui.media.page import (
    IMAGE_METHODS, MediaPageServices, MediaPageState, install_media_page, method_fields, result_css,
)

API = "/media/api"
SUFFIX = {"Video": ".mp4", "Image": ".png", "Audio": ".wav"}
ENHANCE_NAMES = ("mode", "selected_media", "option", "seed", "seedvr2_model", "ltx25_model", "ltx25_prompt",
                 "force_offload", "upscale_resolution")


class FakeController:
    """The Media controller's surface, over one folder per type."""

    def __init__(self, root: Path):
        self.root = root
        for kind in SUFFIX:
            (root / kind).mkdir(parents=True, exist_ok=True)

    def add(self, kind, name, data=b"media"):
        path = self.root / kind / name
        path.write_bytes(data)
        return path

    def gallery_media_download_path(self, media, mode):
        path = Path(media).resolve()
        if not path.is_relative_to((self.root / mode).resolve()):
            raise ValueError("Not a managed file.")
        return f"/files/{path.name}"

    def list_media_paths(self, mode):
        return sorted((self.root / mode).iterdir())

    def refresh_media_page(self, mode, limit, *, paths=None):
        listed = list(paths.paths)[:limit]
        total = int(getattr(paths, "total", len(paths.paths)))
        return SimpleNamespace(items=tuple((str(self.root / f"{path.stem}.webp"), f"Fake · {path.name}") for path in listed),
                               paths=tuple(str(path) for path in listed), total=total,
                               next_cursor=limit if total > limit else None, status=f"{len(listed)} shown")

    def result(self, mode, message, selected=None):
        return ([], [], message, None, None, None, "", selected, False)

    def import_gallery_media(self, mode, uploaded):
        source = Path(uploaded)
        # As the real controller does, every import gets a name of its own.
        target = self.root / mode / f"import_{uuid.uuid4().hex[:8]}_{source.name}"
        shutil.copy(source, target)
        return self.result(mode, f"Imported `{source.name}`", str(target))

    def delete_selected_gallery_media(self, mode, selected, confirmed):
        Path(selected).unlink()
        return self.result(mode, f"Deleted **{Path(selected).name}**")

    def empty_generated_media_gallery(self, mode, selected, confirmed):
        count = 0
        for path in self.list_media_paths(mode):
            path.unlink()
            count += 1
        return self.result(mode, f"Deleted {count} item(s)")


class FakeIndex:
    def __init__(self, controller):
        self.controller = controller
        self.versions = {}
        self.favorites = set()

    def inventory(self, mode, query="", favorite=False, *, limit=None, engine="", sort="newest"):
        paths = [path for path in self.controller.list_media_paths(mode)
                 if query.lower() in path.name.lower() and (not favorite or str(path) in self.favorites)]
        records = tuple({"path": str(path), "favorite": int(str(path) in self.favorites)} for path in paths)
        return SimpleNamespace(paths=tuple(paths), records=records, total=len(paths), kind=mode)

    def summary(self):
        return ({kind: len(self.controller.list_media_paths(kind)) for kind in SUFFIX},
                {"Video": ["MiniMax H3"], "Image": ["FLUX 3"]})

    def rebuild(self):
        yield "Scanning historical video files…"
        yield "Historical scan complete: 0 files."


class MediaPageTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        self.controller = FakeController(self.root / "library")
        self.index = FakeIndex(self.controller)
        self.queued, self.enhanced = [], []
        set_as = SimpleNamespace(names=["LTX · First frame", "Song · Visual inspiration"], queue=self.queue)
        self.pages = MediaPageState(MediaPageServices(
            controller=self.controller, index=lambda: self.index, set_as=lambda: set_as, enhance=True,
            interrupt=lambda request, family, job_id: JOBS.cancel(require_owner(request), family, None, None,
                                                                 job_id=job_id)))
        previous = JOBS.callbacks.get("gallery")
        JOBS.callbacks["gallery"] = owned_generation(self.enhancer, "gallery", input_names=ENHANCE_NAMES)
        self.addCleanup(lambda: JOBS.callbacks.update({"gallery": previous}) if previous
                        else JOBS.callbacks.pop("gallery", None))
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_media_page(app, self.pages)
        self.client = TestClient(app)
        self.boot = self.ok(self.client.get(f"{API}/boot"))

    # Helpers ------------------------------------------------------------------
    def ok(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def refused(self, response, text):
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn(text, response.json()["error"])

    def queue(self, owner, name, path):
        self.queued.append((name, path))
        return f"Set image as {name}. Open Create to use it."

    def enhancer(self, *values):
        self.enhanced.append(dict(zip(ENHANCE_NAMES, values)))
        source = Path(values[1])
        result = source.with_name(f"{source.stem}_seedvr2{source.suffix}")
        result.write_bytes(b"enhanced")
        yield ([], [], "Preparing", None, None, None, "", None, False, "Preparing SeedVR2 2x")
        yield ([], [], "Completed", str(result), None, None, "", str(result), False, "Completed SeedVR2 2x in 1.0s")

    def indexed(self, kind, name, metadata=None):
        path = self.controller.add(kind, name)
        self.store.index_assets([(path, kind, metadata or {"family": "flux3"})])
        return path

    def wait(self, kind):
        for _ in range(100):
            run = self.ok(self.client.get(f"{API}/run"))["runs"][kind]
            if run and not run["active"]:
                return run
            time.sleep(0.05)
        self.fail(f"The {kind} run did not finish.")

    # The page --------------------------------------------------------------------
    def test_page_and_result_view_assets_are_served(self):
        self.assertIn("app.js", self.client.get("/media/").text)
        self.assertEqual(self.client.get("/media/app.css").status_code, 200)
        self.assertEqual(self.client.get("/media/other.txt").status_code, 404)
        css = self.client.get("/media/results.css").text
        self.assertIn(".h3-dub-player", css)
        self.assertNotIn(".h3-workspace", css)
        script = self.client.get("/media/results.js").text
        for name in ("followSubtitles", "bindPlayer", "bindStage"):
            self.assertIn(name, script)
        self.assertTrue(result_css())

    def test_boot_offers_what_the_gradio_library_offered(self):
        enhance = self.boot["enhance"]
        self.assertEqual(enhance["methods"]["Video"], list(catalog.POSTPROCESS_OPTIONS))
        self.assertEqual(enhance["methods"]["Image"], list(IMAGE_METHODS))
        self.assertEqual(enhance["default_methods"], {
            "Video": "ReCaVSR 4x",
            "Image": "Kandinsky ImageSR 4x",
        })
        self.assertEqual(enhance["resolution"], catalog.DEFAULT_UPSCALE_RESOLUTION)
        self.assertEqual(self.boot["set_as"], ["LTX · First frame", "Song · Visual inspiration"])
        self.assertEqual([value for _label, value in self.boot["sorts"]], ["newest", "oldest", "name"])

    def test_method_fields_follow_the_gradio_rules(self):
        seedvr2 = method_fields(catalog.SEEDVR2_UPSCALE)
        self.assertTrue(seedvr2["seedvr2"] and seedvr2["resolution"] and seedvr2["seed"])
        self.assertFalse(seedvr2["prompt"] or seedvr2["ltx_model"])
        refine = method_fields(catalog.H3_REFINEMENT)
        self.assertTrue(refine["resolution"])
        self.assertFalse(refine["seed"] or refine["seedvr2"])
        relay = method_fields(next(iter(catalog.RELAYVSR_OPTIONS)))
        self.assertFalse(relay["resolution"])
        deblur = method_fields(catalog.LTX25_DEBLUR)
        self.assertTrue(deblur["ltx_model"] and deblur["prompt"])
        self.assertFalse(deblur["resolution"])
        self.assertIn("focus restoration", deblur["prompt_hint"])
        interpolation = method_fields("48 fps interpolation")
        self.assertFalse(any(value for key, value in interpolation.items() if key != "prompt_hint"))

    # Browsing --------------------------------------------------------------------
    def test_items_list_one_type_with_counts_engines_and_favorites(self):
        first = self.controller.add("Image", "a.png")
        self.controller.add("Image", "b.png")
        self.controller.add("Video", "clip.mp4")
        self.index.favorites.add(str(first))
        found = self.ok(self.client.get(f"{API}/items", params={"mode": "Image"}))
        self.assertEqual([item["name"] for item in found["items"]], ["a.png", "b.png"])
        self.assertEqual(found["counts"], {"Video": 1, "Image": 2, "Audio": 0})
        self.assertEqual(found["engines"], ["FLUX 3"])
        self.assertTrue(found["items"][0]["favorite"])
        self.assertTrue(found["items"][0]["thumb"].startswith("/media-previews/a.webp"))
        starred = self.ok(self.client.get(f"{API}/items", params={"mode": "Image", "favorite": True}))
        self.assertEqual([item["name"] for item in starred["items"]], ["a.png"])
        paged = self.ok(self.client.get(f"{API}/items", params={"mode": "Image", "limit": 1}))
        self.assertTrue(paged["more"])
        self.assertEqual(paged["total"], 2)
        self.refused(self.client.get(f"{API}/items", params={"mode": "Other"}), "Video, Image or Audio")

    def test_items_expose_table_metadata_specs_seed_size_and_protection(self):
        img = self.indexed("Image", "hero_still.png", {
            "family": "FLUX 3",
            "resolution": "1920x1080",
            "seed": 994210,
            "_media": {"family": "FLUX 3", "size": 2_457_600},
        })
        vid = self.indexed("Video", "shot_01.mp4", {
            "family": "LTX 2.5",
            "width": 1280,
            "height": 720,
            "fps": 24,
            "duration": 6,
            "seed": 7711,
            "_media": {"family": "LTX 2.5", "size": 18_432_000},
        })
        orig_inventory = self.index.inventory

        def store_inventory(mode, query="", favorite=False, *, limit=None, engine="", sort="newest"):
            rows, total = self.store.catalog_page(
                kind=mode, query=query, favorite=favorite, limit=limit,
                roots=(self.controller.root.resolve(),), engine=engine, sort=sort,
            )
            return SimpleNamespace(
                paths=tuple(Path(r["path"]) for r in rows),
                records=tuple(rows),
                total=total,
                kind=mode,
            )

        fake_job = SimpleNamespace(snapshot_json="{}", values=lambda: {"selected_media": str(img.resolve())})
        with patch.object(self.index, "inventory", side_effect=store_inventory):
            with JOBS.lock:
                JOBS.active["test-protect"] = fake_job
            try:
                found = self.ok(self.client.get(f"{API}/items", params={"mode": "All"}))
            finally:
                with JOBS.lock:
                    JOBS.active.pop("test-protect", None)
        by_name = {item["name"]: item for item in found["items"]}
        self.assertEqual(by_name["hero_still.png"]["specs"], "1920x1080")
        self.assertEqual(by_name["hero_still.png"]["seed"], "994210")
        self.assertEqual(by_name["hero_still.png"]["size_bytes"], 2_457_600)
        self.assertTrue(by_name["hero_still.png"]["protected"])
        self.assertEqual(by_name["shot_01.mp4"]["specs"], "1280×720 · 24fps · 6s")
        self.assertEqual(by_name["shot_01.mp4"]["seed"], "7711")
        self.assertEqual(by_name["shot_01.mp4"]["size_bytes"], 18_432_000)
        self.assertFalse(by_name["shot_01.mp4"]["protected"])
        _ = (orig_inventory, vid)

    def test_unknown_engine_filter_shows_every_engine(self):
        self.controller.add("Video", "clip.mp4")
        found = self.ok(self.client.get(f"{API}/items", params={"mode": "Video", "engine": "Gone"}))
        self.assertEqual(found["engine"], "")

    # The selected item ------------------------------------------------------------
    def test_item_describes_settings_lineage_and_identity(self):
        path = self.indexed("Image", "portrait.png", {"family": "flux3", "job_id": "abcdef1234"})
        item = self.ok(self.client.get(f"{API}/item", params={"mode": "Image", "path": str(path)}))
        self.assertEqual(item["name"], "portrait.png")
        self.assertEqual(item["settings"], "Settings unavailable for this output.")
        self.assertTrue(item["asset_id"])
        self.assertIn("portrait.png", item["identity"])
        current = [step for step in item["lineage"] if step["current"]]
        self.assertEqual(current[0]["name"], "portrait.png")
        self.assertIn("Job abcdef12", [step["name"] for step in item["lineage"]])
        self.assertEqual(item["views"], {"soundstage": "", "dub": "", "stage": "", "switch": False})
        self.assertEqual(self.client.get(item["url"]).content, b"media")
        download = self.client.get(item["download"])
        self.assertIn("attachment", download.headers["content-disposition"])

    def test_files_outside_the_library_are_refused(self):
        outside = self.root / "secret.png"
        outside.write_bytes(b"secret")
        self.refused(self.client.get(f"{API}/item", params={"mode": "Image", "path": str(outside)}), "unavailable")
        self.assertEqual(self.client.get(f"{API}/file", params={"mode": "Image", "path": str(outside)}).status_code, 404)
        clip = self.controller.add("Video", "clip.mp4")
        # A video is not an image, and an item with no dub has no tracks.
        self.assertEqual(self.client.get(f"{API}/file", params={"mode": "Image", "path": str(clip)}).status_code, 404)
        self.assertEqual(self.client.get(f"{API}/track", params={"mode": "Video", "path": str(clip),
                                                                  "name": "dub"}).status_code, 404)

    def test_tags_and_favorite_are_saved(self):
        path = self.indexed("Image", "portrait.png")
        item = self.ok(self.client.post(f"{API}/annotate", json={"mode": "Image", "path": str(path),
                                                                   "tags": "keeper, harbor"}))
        self.assertEqual(item["tags"], "harbor, keeper")
        self.assertFalse(item["favorite"])
        item = self.ok(self.client.post(f"{API}/annotate", json={"mode": "Image", "path": str(path), "favorite": True}))
        self.assertTrue(item["favorite"])
        self.assertEqual(item["tags"], "harbor, keeper")
        loose = self.controller.add("Image", "loose.png")
        self.refused(self.client.post(f"{API}/annotate", json={"mode": "Image", "path": str(loose), "favorite": True}),
                     "Scan historical media")

    # Deletion ------------------------------------------------------------------------
    def test_deleting_the_selection_names_it_and_confirms(self):
        path = self.controller.add("Video", "clip.mp4")
        message = self.ok(self.client.post(f"{API}/delete/prepare", json={
            "mode": "Video", "path": str(path), "action": "selected"}))["message"]
        self.assertIn("1 video item(s)", message)
        self.assertIn("clip.mp4", message)
        self.refused(self.client.post(f"{API}/delete/confirm", json={"mode": "Video", "path": None}),
                     "selection changed")
        self.ok(self.client.post(f"{API}/delete/prepare", json={"mode": "Video", "path": str(path), "action": "selected"}))
        answer = self.ok(self.client.post(f"{API}/delete/confirm", json={"mode": "Video", "path": str(path)}))
        self.assertIn("Deleted clip.mp4", answer["message"])
        self.assertFalse(path.exists())

    def test_emptying_a_library_lists_names_and_refuses_changed_media(self):
        for index in range(5):
            self.controller.add("Audio", f"take{index}.wav")
        message = self.ok(self.client.post(f"{API}/delete/prepare", json={
            "mode": "Audio", "path": None, "action": "library"}))["message"]
        self.assertIn("5 audio item(s)", message)
        self.assertIn("and 2 more", message)
        (self.controller.root / "Audio" / "take0.wav").write_bytes(b"changed media")
        self.refused(self.client.post(f"{API}/delete/confirm", json={"mode": "Audio", "path": None}), "media changed")
        self.ok(self.client.post(f"{API}/delete/prepare", json={"mode": "Audio", "path": None, "action": "library"}))
        self.ok(self.client.post(f"{API}/delete/confirm", json={"mode": "Audio", "path": None}))
        self.assertEqual(self.controller.list_media_paths("Audio"), [])

    def test_an_empty_library_has_nothing_to_delete(self):
        self.refused(self.client.post(f"{API}/delete/prepare", json={"mode": "Image", "action": "library"}),
                     "This library is empty.")
        self.refused(self.client.post(f"{API}/delete/prepare", json={"mode": "Image", "path": "x", "action": "selected"}),
                     "Select an item")

    # Import, Set as, scan -----------------------------------------------------------------
    def test_import_files_the_upload_under_its_type(self):
        answer = self.ok(self.client.post(f"{API}/import", files=[("files", ("photo.png", b"png", "image/png"))]))
        self.assertEqual(answer["mode"], "Image")
        self.assertTrue(Path(answer["selected"]).is_file())
        self.assertIn("photo.png", answer["status"])
        self.assertEqual(answer["failed"], [])
        self.refused(self.client.post(f"{API}/import", files=[("files", ("notes.txt", b"x", "text/plain"))]),
                     "not a video, image, or audio file")

    def test_a_batch_imports_each_file_under_its_own_type(self):
        answer = self.ok(self.client.post(f"{API}/import", files=[
            ("files", ("a.png", b"a", "image/png")), ("files", ("b.png", b"b", "image/png")),
            ("files", ("clip.mp4", b"v", "video/mp4")), ("files", ("notes.txt", b"x", "text/plain")),
            # The same name twice stays two files.
            ("files", ("a.png", b"other", "image/png")),
        ]))
        self.assertEqual([item["mode"] for item in answer["imported"]], ["Image", "Image", "Video", "Image"])
        self.assertEqual(answer["failed"], [{"name": "notes.txt",
                                             "error": "notes.txt is not a video, image, or audio file."}])
        self.assertEqual(answer["status"], "Added 4 files (3 images, 1 video). Not added: notes.txt.")
        # The page shows the last file added.
        self.assertEqual((answer["mode"], answer["selected"]), ("Image", answer["imported"][-1]["selected"]))
        self.assertEqual(len(self.controller.list_media_paths("Image")), 3)
        self.assertEqual(len(self.controller.list_media_paths("Video")), 1)

    def test_a_batch_has_a_limit(self):
        from h3_ui.media import page

        with patch.object(page, "IMPORT_LIMIT", 2):
            self.refused(self.client.post(f"{API}/import", files=[
                ("files", (f"{index}.png", b"x", "image/png")) for index in range(3)]), "up to 2 files")

    def test_set_as_queues_a_library_image(self):
        image = self.controller.add("Image", "frame.png")
        answer = self.ok(self.client.post(f"{API}/set-as", json={"path": str(image), "name": "LTX · First frame"}))
        self.assertEqual(answer["message"], "Set image as LTX · First frame. Open Create to use it.")
        self.assertEqual(self.queued, [("LTX · First frame", str(image))])
        clip = self.controller.add("Video", "clip.mp4")
        self.refused(self.client.post(f"{API}/set-as", json={"path": str(clip), "name": "LTX · First frame"}),
                     "unavailable")

    def test_scan_reports_progress_until_done(self):
        self.ok(self.client.post(f"{API}/scan"))
        run = self.wait("scan")
        self.assertEqual(run["status"], "Historical scan complete: 0 files.")

    def test_downloads_are_off_without_their_handlers(self):
        self.assertFalse(self.boot["downloads"])
        self.refused(self.client.post(f"{API}/download", json={"url": "https://example.com/v"}), "aren't available")

    # Enhancement ---------------------------------------------------------------------------
    def test_enhance_runs_the_gallery_job_and_reports_the_copy(self):
        clip = self.controller.add("Video", "clip.mp4")
        self.ok(self.client.post(f"{API}/enhance", json={
            "mode": "Video", "path": str(clip), "method": catalog.SEEDVR2_UPSCALE, "seed": 7,
            "seedvr2_model": next(iter(models.SEEDVR2_MODEL_CHOICES)), "ltx_model": None, "prompt": "",
            "force_offload": True, "resolution": catalog.DEFAULT_UPSCALE_RESOLUTION}))
        run = self.wait("enhance")
        self.assertIsNone(run["error"], run)
        self.assertEqual(run["status"], "Completed SeedVR2 2x in 1.0s")
        self.assertTrue(str(run["result"]).endswith("_seedvr2.mp4"), run)
        self.assertEqual(run["mode"], "Video")
        values = self.enhanced[0]
        self.assertEqual((values["option"], values["seed"], values["force_offload"]),
                         (catalog.SEEDVR2_UPSCALE, 7, True))
        # An unset dropdown takes its default, as the Gradio control started on it.
        self.assertEqual(values["ltx25_model"], models.DEFAULT_LTX25_MODEL)

    def test_enhance_refuses_values_its_dropdowns_never_offered(self):
        clip = self.controller.add("Video", "clip.mp4")
        base = {"mode": "Video", "path": str(clip), "method": catalog.SEEDVR2_UPSCALE}
        for name, label in (("seedvr2_model", "SeedVR2 model"), ("ltx_model", "finishing LTX model"),
                            ("resolution", "target resolution")):
            with self.subTest(name=name):
                self.refused(self.client.post(f"{API}/enhance", json={**base, name: "Made up"}), label)
        self.refused(self.client.post(f"{API}/enhance", json={**base, "seed": "x"}), "whole number")
        self.assertEqual(self.enhanced, [])

    def test_batch_enhancement_reuses_settings_in_selection_order_and_continues_after_failure(self):
        first, broken, last = (self.controller.add("Image", f"{name}.png", name.encode())
                               for name in ("z", "broken", "a"))
        calls = []

        def enhance(*values):
            name = Path(values[1]).read_text()
            calls.append(name)
            if name == broken.stem:
                yield ([], [], "Failed", None, None, None, "", None, False, "Unreadable image.")
            else:
                yield from self.enhancer(*values)

        with patch.dict(JOBS.callbacks, gallery=owned_generation(enhance, "gallery", input_names=ENHANCE_NAMES)):
            self.ok(self.client.post(f"{API}/enhance", json={
                "mode": "Image", "paths": [str(first), str(broken), str(first), str(last)],
                "method": catalog.SEEDVR2_UPSCALE, "seed": 12, "force_offload": True,
            }))
            run = self.wait("enhance")
        self.assertEqual(calls, [first.stem, broken.stem, last.stem])
        self.assertEqual([(item["seed"], item["force_offload"]) for item in self.enhanced], [(12, True)] * 2)
        self.assertTrue(run["batch"])
        self.assertEqual(run["status"], "Batch finished. 2 of 3 completed. 1 failed. broken.png — Unreadable image.")
        self.assertTrue(all(path.is_file() for path in (first, broken, last)))

    def test_batch_rejects_mixed_media_before_starting(self):
        image = self.controller.add("Image", "frame.png")
        video = self.controller.add("Video", "clip.mp4")
        self.refused(self.client.post(f"{API}/enhance", json={
            "mode": "Image", "paths": [str(image), str(video)], "method": catalog.SEEDVR2_UPSCALE,
        }), "unavailable in the current library")
        self.assertIsNone(self.ok(self.client.get(f"{API}/run"))["runs"]["enhance"])

    def test_batch_interrupt_skips_waiting_files_and_releases_their_deletion_protection(self):
        first, second = (self.controller.add("Video", f"{number}.mp4", str(number).encode()) for number in (1, 2))
        started, release = Event(), Event()
        calls = []

        def enhance(*values):
            calls.append(Path(values[1]).read_text())
            started.set()
            release.wait(5)
            check_cancelled()
            yield from self.enhancer(*values)

        with patch.dict(JOBS.callbacks, gallery=owned_generation(enhance, "gallery", input_names=ENHANCE_NAMES)):
            self.ok(self.client.post(f"{API}/enhance", json={
                "mode": "Video", "paths": [str(first), str(second)], "method": catalog.SEEDVR2_UPSCALE,
            }))
            deletion = {"mode": "Video", "path": str(second), "action": "selected"}
            try:
                self.assertTrue(started.wait(5))
                self.ok(self.client.post(f"{API}/delete/prepare", json=deletion))
                self.refused(self.client.post(f"{API}/delete/confirm", json=deletion), "uses this media")
                self.ok(self.client.post(f"{API}/enhance/stop"))
            finally:
                release.set()
            run = self.wait("enhance")
        self.assertEqual(calls, [first.stem])
        self.assertEqual(run["status"], "Batch interrupted. 0 of 2 completed.")
        self.ok(self.client.post(f"{API}/delete/prepare", json=deletion))
        self.ok(self.client.post(f"{API}/delete/confirm", json=deletion))

    def test_layer_decomposition_uses_the_image_queue_and_preserves_the_plan(self):
        source = self.indexed("Image", "poster.png")
        values = {"mode": "Image", "path": str(source), "method": LAYER_DECOMPOSITION}
        self.refused(self.client.post(f"{API}/enhance", json={**values, "layer_count": 36}), "2 to 35")
        self.refused(self.client.post(f"{API}/enhance", json={**values, "layer_count": 2.5}), "whole number")
        self.ok(self.client.post(f"{API}/enhance", json={**values, "layer_count": 2, "layer_plan": "Title\nBackground"}))
        run = self.wait("enhance")
        self.assertIsNone(run["error"], run)
        self.assertEqual(
            json.loads(self.enhanced[0]["ltx25_prompt"]),
            {"count": 2, "plan": "Title\nBackground", "resolution": 1024, "mode": "general"},
        )
        self.assertEqual(self.enhanced[0]["option"], LAYER_DECOMPOSITION)

    def test_layer_decomposition_supports_512_resolution_and_bbox_mode(self):
        from h3_app.workflows.ming_layers import layer_prompt

        source = self.indexed("Image", "scene.png")
        values = {"mode": "Image", "path": str(source), "method": LAYER_DECOMPOSITION}
        self.refused(self.client.post(f"{API}/enhance", json={**values, "layer_resolution": 768}), "512 or 1024")
        self.refused(self.client.post(f"{API}/enhance", json={**values, "layer_mode": "bbox", "layer_boxes": []}), "at least one")
        self.refused(
            self.client.post(f"{API}/enhance", json={**values, "layer_mode": "bbox", "layer_boxes": [{"box": [500, 10, 400, 200]}]}),
            "0–999 xyxy",
        )
        boxes = [{"box": [100, 120, 450, 680], "label": "cat figurine"}, {"box": [500, 200, 900, 820], "label": ""}]
        self.ok(self.client.post(f"{API}/enhance", json={
            **values, "layer_mode": "bbox", "layer_resolution": 512, "layer_boxes": boxes,
        }))
        run = self.wait("enhance")
        self.assertIsNone(run["error"], run)
        payload = json.loads(self.enhanced[-1]["ltx25_prompt"])
        self.assertEqual(payload["count"], 3)
        self.assertEqual(payload["resolution"], 512)
        self.assertEqual(payload["mode"], "bbox")
        self.assertEqual(payload["boxes"], boxes)
        rendered = layer_prompt(payload["count"], "", mode="bbox", boxes=boxes)
        self.assertIn("Number of layers: 3", rendered)
        self.assertIn("[100, 120, 450, 680]", rendered)
        self.assertIn("; target: cat figurine.", rendered)
        self.assertIn("Layer 3: The remaining background.", rendered)

    def test_layer_auto_plan_endpoint_and_parser(self):
        from h3_app.workflows.ming_layers import parse_planned_layers

        count, plan = parse_planned_layers("Layer 1: Front Hair. Bangs\nLayer 2: Head. Base\nLayer 3: Background. White")
        self.assertEqual(count, 3)
        self.assertIn("Layer 1: Front Hair. Bangs", plan)
        with self.assertRaisesRegex(H3Error, "more than 35 layers"):
            parse_planned_layers("\n".join(f"Layer {index}: Part" for index in range(1, 37)))

        source = self.indexed("Image", "character.png")
        with patch(
            "h3_ui.media.enhance_routes.plan_layers_with_gemini",
            return_value={"count": 5, "plan": "Layer 1: Hair\nLayer 5: Background", "mode": "rigging", "model": "gemini-3.5-flash-lite"},
        ) as planner:
            reply = self.ok(self.client.post(f"{API}/layers/plan", json={"path": str(source), "layer_mode": "rigging"}))
        self.assertEqual(reply["count"], 5)
        self.assertEqual(reply["mode"], "rigging")
        planner.assert_called_once()
        self.assertEqual(planner.call_args.kwargs["mode"], "rigging")

    def test_layer_project_reopens_and_exports_edited_stack(self):
        result = self.root / "library" / "Image" / "poster_layers.png"
        front, back = self.root / "front.png", self.root / "back.png"
        red = Image.new("RGBA", (3, 2))
        red.putpixel((0, 0), (255, 0, 0, 255))
        red.save(front)
        Image.new("RGBA", (3, 2), (0, 0, 255, 255)).save(back)
        create_layer_project(result, [front, back], (3, 2))
        source = self.indexed("Image", "poster.png")
        source_id = uuid.uuid5(uuid.NAMESPACE_URL, source.resolve().as_uri()).hex
        self.store.index_assets([(result, "Image", {"source_asset_ids": [source_id]})])
        params = {"path": str(result)}
        item = self.ok(self.client.get(f"{API}/item", params={**params, "mode": "Image"}))
        self.assertTrue(item["layered"])
        self.assertEqual(item["layer_source"]["name"], "poster.png")
        self.assertEqual(self.client.get(item["layer_source"]["url"]).content, source.read_bytes())
        source.unlink()
        self.assertNotIn("layer_source", self.ok(self.client.get(f"{API}/item", params={**params, "mode": "Image"})))
        project = self.ok(self.client.get(f"{API}/layers", params=params))
        layers = project["layers"]
        self.assertEqual([layer["id"] for layer in layers], [1, 2])
        layers[0].update(name="Title", x=1, opacity=50)
        layers[1]["visible"] = False
        edits = {**params, "revision": project["revision"], "layers": layers[::-1]}
        saved = self.ok(self.client.post(f"{API}/layers", json=edits))
        self.refused(self.client.post(f"{API}/layers", json=edits), "project changed")
        self.assertEqual(saved, self.ok(self.client.get(f"{API}/layers", params=params)))
        response = self.client.get(f"{API}/layers/png", params={**params, "download": True})
        self.assertEqual(response.status_code, 200)
        self.assertIn("attachment", response.headers["Content-Disposition"])
        with Image.open(BytesIO(response.content)) as composite:
            self.assertEqual(composite.getpixel((0, 0))[3], 0)
            self.assertEqual(composite.getpixel((1, 0)), (255, 0, 0, 128))
        # The standalone gallery PNG on disk is also updated so Set as and Enhance see saved edits.
        self.assertEqual(result.read_bytes(), response.content)
        with Image.open(result) as published:
            self.assertEqual(published.getpixel((0, 0))[3], 0)
            self.assertEqual(published.getpixel((1, 0)), (255, 0, 0, 128))
        raw = self.client.get(f"{API}/layers/png", params={**params, "layer": 1})
        with Image.open(BytesIO(raw.content)) as layer:
            self.assertEqual(layer.getpixel((0, 0)), (255, 0, 0, 255))
        archive = self.client.get(f"{API}/layers/ora", params=params)
        with ZipFile(BytesIO(archive.content)) as ora:
            self.assertEqual(ora.read("mimetype"), b"image/openraster")
            self.assertEqual(ora.read("mergedimage.png"), response.content)
            self.assertIn(b'name="Title"', ora.read("stack.xml"))
            self.assertIn(b'visibility="hidden"', ora.read("stack.xml"))
        self.refused(self.client.get(f"{API}/layers", params={"path": str(front)}), "unavailable")

    def test_layer_save_preserves_both_files_when_the_gallery_png_cannot_be_replaced(self):
        frame = self.root / "front.png"
        Image.new("RGBA", (3, 2), "red").save(frame)
        result = self.root / "library" / "Image" / "locked_layers.png"
        create_layer_project(result, [frame], (3, 2))
        self.store.index_assets([(result, "Image", {})])
        params = {"path": str(result)}
        project = self.ok(self.client.get(f"{API}/layers", params=params))
        previous_png = result.read_bytes()
        previous_archive = self.client.get(f"{API}/layers/ora", params=params).content
        edits = {**params, "revision": project["revision"], "layers": [{**project["layers"][0], "visible": False}]}

        replace = Path.replace

        def replace_unless_locked(path, target):
            if target == result:
                raise PermissionError("Gallery PNG is open")
            return replace(path, target)

        with patch.object(Path, "replace", replace_unless_locked):
            self.refused(self.client.post(f"{API}/layers", json=edits), "Could not save the layer project")
        self.assertEqual(result.read_bytes(), previous_png)
        self.assertEqual(self.client.get(f"{API}/layers/ora", params=params).content, previous_archive)
        self.assertEqual(self.ok(self.client.get(f"{API}/layers", params=params)), project)

        saved = self.ok(self.client.post(f"{API}/layers", json=edits))
        self.assertNotEqual(saved["revision"], project["revision"])
        self.assertNotEqual(result.read_bytes(), previous_png)
        self.assertEqual(result.read_bytes(), self.client.get(f"{API}/layers/png", params=params).content)

    def test_layer_save_invalidates_thumbnail_and_blocks_stale_deletion_confirmation(self):
        from h3_app import gallery_store
        from h3_app.config import RuntimeConfig
        from h3_app.layered_images import layer_project_path
        from h3_app.media_catalog import MediaCatalog

        result = self.root / "library" / "Image" / "editable_layers.png"
        front, back = self.root / "red.png", self.root / "blue.png"
        Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(front)
        Image.new("RGBA", (8, 8), (0, 0, 255, 255)).save(back)
        create_layer_project(result, [front, back], (8, 8))
        source = self.indexed("Image", "orig.png")
        source_id = uuid.uuid5(uuid.NAMESPACE_URL, source.resolve().as_uri()).hex
        runtime = RuntimeConfig(
            script_dir=self.root,
            comfy_url="http://comfy",
            comfy_dir=self.root / "comfy",
            models_config=self.root / "models.json",
            outputs_dir=self.root / "library",
        )
        self.index.catalog = MediaCatalog(self.store, lambda: runtime)
        self.index.catalog.register(result, {"source_asset_ids": [source_id]})
        thumb = gallery_store.gallery_image_thumbnail_path(result, runtime=runtime)
        self.assertTrue(thumb.is_file())
        with Image.open(thumb) as before_thumb:
            self.assertGreater(before_thumb.getpixel((4, 4))[0], 200)

        # Prepare deletion before saving a layer edit in another tab.
        self.ok(self.client.post(f"{API}/delete/prepare", json={
            "mode": "Image", "path": str(result), "action": "selected",
        }))
        project = self.ok(self.client.get(f"{API}/layers", params={"path": str(result)}))
        layers = project["layers"]
        layers[0]["visible"] = False
        layers[1]["visible"] = False
        saved = self.ok(self.client.post(f"{API}/layers", json={
            "path": str(result), "revision": project["revision"], "layers": layers,
        }))
        # Both gallery PNG and its regenerated thumbnail reflect the hidden layers, and lineage survives.
        with Image.open(result) as after_png:
            self.assertEqual(after_png.getpixel((4, 4))[3], 0)
        with Image.open(thumb) as after_thumb:
            self.assertLess(after_thumb.getpixel((4, 4))[0], 60)
        described = self.ok(self.client.get(f"{API}/item", params={"mode": "Image", "path": str(result)}))
        self.assertEqual(described["layer_source"]["name"], "orig.png")

        # Stale deletion confirmation is refused and preserves both the PNG and .ora project.
        self.refused(self.client.post(f"{API}/delete/confirm", json={
            "mode": "Image", "path": str(result),
        }), "changed")
        self.assertTrue(result.is_file())
        self.assertTrue(layer_project_path(result).is_file())

        # Even an .ora-only edit (e.g. stack metadata change while PNG stat stays identical) invalidates deletion.
        self.ok(self.client.post(f"{API}/delete/prepare", json={
            "mode": "Image", "path": str(result), "action": "selected",
        }))
        stat_before = result.stat()
        layers = saved["layers"]
        layers[0]["name"] = "Renamed layer"
        self.ok(self.client.post(f"{API}/layers", json={
            "path": str(result), "revision": saved["revision"], "layers": layers,
        }))
        import os
        os.utime(result, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))
        self.refused(self.client.post(f"{API}/delete/confirm", json={
            "mode": "Image", "path": str(result),
        }), "changed")
        self.assertTrue(result.is_file())
        self.assertTrue(layer_project_path(result).is_file())

    def test_ming_layer_graph_samples_one_sequence_and_decodes_each_layer(self):
        graph = build_ming_layers_graph(
            source="photo.png", width=1024, height=768, count=2, prompt="Decompose", seed=9, token="test",
        )
        inputs = lambda kind: [node["inputs"] for node in graph.values() if node["class_type"] == kind]
        self.assertEqual(inputs("EmptyHunyuanLatentVideo")[0]["length"], 9)
        self.assertEqual(inputs("KSampler")[0]["cfg"], 2.0)
        self.assertEqual([node["index"] for node in inputs("LatentCut")], [1, 2])
        self.assertEqual(
            [node["filename_prefix"] for node in inputs("SaveImage")],
            [f"h3/{LAYER_STAGING}/test_01", f"h3/{LAYER_STAGING}/test_02"],
        )

    def test_enhance_refuses_audio_and_methods_of_another_type(self):
        take = self.controller.add("Audio", "take.wav")
        self.refused(self.client.post(f"{API}/enhance", json={"mode": "Audio", "path": str(take),
                                                              "method": catalog.SEEDVR2_UPSCALE}), "playback")
        image = self.controller.add("Image", "frame.png")
        self.refused(self.client.post(f"{API}/enhance", json={"mode": "Image", "path": str(image),
                                                              "method": catalog.H3_REFINEMENT}), "Choose an enhancement")

    def test_interrupt_with_nothing_running(self):
        self.assertEqual(self.ok(self.client.post(f"{API}/enhance/stop"))["message"], "Nothing is running.")

    def test_item_extracts_structured_prompt_parameters_and_lineage_targets(self):
        from h3_app.provenance import write_snapshot

        source = self.indexed("Image", "start_frame.png", {"family": "flux3"})
        source_id = uuid.uuid5(uuid.NAMESPACE_URL, source.resolve().as_uri()).hex
        clip = self.controller.add("Video", "harbor.mp4", b"video-bytes")
        write_snapshot(clip, {
            "family": "MiniMax H3",
            "method": "ReCaVSR 4x",
            "resolution": "1920x1080",
            "fps": 24,
            "frames": 193,
            "seed": 48109244,
            "prompt": "Rain-slicked harbor pier under amber lanterns.",
        })
        self.store.index_assets([(clip, "Video", {"family": "MiniMax H3", "source_asset_ids": [source_id]})])

        item = self.ok(self.client.get(f"{API}/item", params={"mode": "Video", "path": str(clip)}))
        self.assertEqual(item["prompt"], "Rain-slicked harbor pier under amber lanterns.")
        params = {entry["label"]: entry["value"] for entry in item["parameters"]}
        self.assertEqual(params["Engine"], "MiniMax H3")
        self.assertEqual(params["Method"], "ReCaVSR 4x")
        self.assertEqual(params["Resolution"], "1920x1080")
        self.assertEqual(params["Seed"], "48109244")
        self.assertIn("24 fps", params["Timing"])
        self.assertEqual(item["summary"]["engine"], "MiniMax H3")
        self.assertFalse(item["summary"]["protected"])

        source_step = next(step for step in item["lineage"] if step["name"] == "start_frame.png")
        self.assertEqual(item["path"], str(clip.resolve()))
        self.assertEqual(source_step["target_path"], str(source.resolve()))
        self.assertEqual(source_step["target_mode"], "Image")

    def test_import_batch_applies_optional_tags_to_indexed_assets(self):
        original_import = self.controller.import_gallery_media

        def import_and_index(mode, uploaded):
            res = original_import(mode, uploaded)
            self.store.index_assets([(Path(res[7]), mode, {"family": "Imported"})])
            return res

        with patch.object(self.controller, "import_gallery_media", side_effect=import_and_index):
            answer = self.ok(self.client.post(
                f"{API}/import",
                data={"tags": "reference, noir"},
                files=[("files", ("scene.png", b"png-data", "image/png"))],
            ))
        item = self.ok(self.client.get(f"{API}/item", params={"mode": "Image", "path": answer["selected"]}))
        self.assertEqual(item["tags"], "noir, reference")

    def test_page_markup_quarantines_library_wipe_into_upkeep_sheet(self):
        html = self.client.get("/media/").text
        manage_start = html.index('id="manage"')
        dialog_start = html.index('id="add-dialog"')
        upkeep_start = html.index('id="add-upkeep"')
        empty_btn = html.index('id="empty-library"')
        self.assertLess(manage_start, dialog_start)
        self.assertGreater(empty_btn, upkeep_start)

    def test_unlimited_svg_single_and_batch_and_svg_serving(self):
        first = self.controller.add("Image", "diagram.png")
        second = self.controller.add("Image", "photo.png")
        svg_item = self.controller.add("Image", "unlimited_svg_1_gallery.svg")
        svg_item.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect width="100" height="100"/></svg>',
            encoding="utf-8",
        )

        # Single image enhance with temperature
        self.ok(self.client.post(f"{API}/enhance", json={
            "mode": "Image",
            "path": str(first),
            "method": catalog.UNLIMITED_SVG,
            "temperature": 0.3,
            "seed": 7,
            "force_offload": True,
        }))
        run = self.wait("enhance")
        self.assertIsNone(run["error"])
        self.assertEqual(self.enhanced[-1]["option"], catalog.UNLIMITED_SVG)
        self.assertEqual(self.enhanced[-1]["ltx25_prompt"], "0.3")
        self.assertEqual(self.enhanced[-1]["seed"], 7)

        # Invalid temperature is rejected upfront
        self.refused(self.client.post(f"{API}/enhance", json={
            "mode": "Image",
            "path": str(first),
            "method": catalog.UNLIMITED_SVG,
            "temperature": 1.5,
        }), "between 0.0 and 1.0")

        # Batch of multiple selected images
        before = len(self.enhanced)
        self.ok(self.client.post(f"{API}/enhance", json={
            "mode": "Image",
            "paths": [str(first), str(second)],
            "method": catalog.UNLIMITED_SVG,
            "temperature": 0.0,
        }))
        batch_run = self.wait("enhance")
        self.assertTrue(batch_run["batch"])
        self.assertIn("2 of 2 completed", batch_run["status"])
        self.assertEqual(len(self.enhanced) - before, 2)
        self.assertEqual(
            [c["option"] for c in self.enhanced[before:]],
            [catalog.UNLIMITED_SVG, catalog.UNLIMITED_SVG],
        )

        # SVG item describes as svg, serves inline with sandbox CSP, and refuses Set as
        described = self.ok(self.client.get(f"{API}/item", params={"mode": "Image", "path": str(svg_item)}))
        self.assertTrue(described.get("svg"))
        inline = self.client.get(f"{API}/file", params={"mode": "Image", "path": str(svg_item)})
        self.assertEqual(inline.status_code, 200)
        self.assertEqual(inline.headers.get("content-security-policy"), "sandbox")
        self.refused(self.client.post(f"{API}/set-as", json={
            "path": str(svg_item),
            "name": "LTX · First frame",
        }), "SVG files cannot be sent")


if __name__ == "__main__":
    unittest.main()
