"""The Storyboard page's JSON API: editing, media, take switching, files and GPU runs."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from threading import Barrier, Event
import time
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from h3_app import storyboard as sb
from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, UI_DEFAULTS
from h3_app.config import RuntimeConfig
from h3_app.contracts import GENERATION_FIELDS
from h3_app.generation.results import GenerationUpdate
from h3_app.jobs import JOBS
from h3_app.provenance import write_snapshot
from h3_app.workspace_store import COOKIE, WorkspaceStore, install_owner_cookie
from h3_ui.storyboard.handlers import MediaLibrary, StoryboardHandlers, StoryboardServices
from h3_ui.storyboard.page import _image_thumbnail, install_storyboard_page

API = "/storyboard/api"
PROFILE_VALUES = {name: UI_DEFAULTS.get(name, f"default-{name}") for name in GENERATION_FIELDS}


def write_latent(path: Path):
    header = json.dumps({"__metadata__": {"h3_prefix_frames": "39"}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header)


class StoryboardPageTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        self.runtime = RuntimeConfig(script_dir=self.root, comfy_url="http://comfy", comfy_dir=self.root / "comfy",
                                     models_config=self.root / "models.json", outputs_dir=self.root / "outputs")
        self.service = sb.StoryboardService(self.store, lambda: self.runtime)
        self.release = None
        self.handlers = StoryboardHandlers(StoryboardServices(
            service=lambda: self.service, generate_take=self.fake_take,
            request_defaults=lambda: dict(PROFILE_VALUES), publish=lambda path, metadata: None,
            free_gpu=lambda: None,
        ))
        self.interrupted = []
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_storyboard_page(app, self.handlers, gpu=True,
                                interrupt=lambda request, family, job_id: self.interrupted.append((family, job_id))
                                or "Stopping.")
        self.client = TestClient(app)

    def fake_take(self, values, graph, outputs):
        yield GenerationUpdate(None, "Sampling")
        video = self.runtime.output_dir / f"{graph.output_prefix}_00001_.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"mp4")
        latent = f"{graph.latent_output_prefix}_00001_.safetensors"
        write_latent(self.runtime.output_dir / latent)
        outputs["latent"] = latent
        yield GenerationUpdate(str(video), "Completed")

    def create(self, story="One.\n\n---\n\nTwo.\n\n---\n\nThree."):
        response = self.client.post(f"{API}/boards", json={"name": "Chase", "story": story})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def scene_url(self, board, index, path=""):
        return f"{API}/boards/{board['id']}/scenes/{board['scenes'][index]['id']}{path}"

    def picture(self, name="pic.png"):
        path = self.root / name
        Image.new("RGB", (800, 800), (10, 120, 90)).save(path)
        return path

    def wait_for_run(self, board):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            run = self.client.get(f"{API}/boards/{board['id']}/run").json()["run"]
            if run and not run["active"]:
                return run
            time.sleep(0.01)
        self.fail("The run never finished.")

    def test_cpu_studio_does_not_advertise_storyboard_generation(self):
        self.assertTrue(self.client.get(f"{API}/boot").json()["gpu"])
        with patch("h3_ui.storyboard.page.is_cpu_only", return_value=True):
            self.assertFalse(self.client.get(f"{API}/boot").json()["gpu"])

    def test_one_read_carries_every_scene_the_page_will_show(self):
        board = self.create()
        self.assertEqual([scene["prompt"] for scene in board["scenes"]], ["One.", "Two.", "Three."])
        self.assertEqual(board["scenes"][1]["state_label"], "Not generated")
        self.assertEqual(self.client.get(f"{API}/boot").json()["boards"], [{"id": board["id"], "name": "Chase", "generated": False}])

    def test_a_field_edit_saves_alone_and_returns_what_it_changed(self):
        board = self.create()
        changed = self.client.patch(self.scene_url(board, 0), json={"prompt": "", "seconds": "8"}).json()
        self.assertEqual(changed["scenes"][0]["seconds"], 8)
        self.assertEqual(changed["scenes"][0]["issues"], ["Write a prompt"])
        self.assertEqual(changed["scenes"][1]["prompt"], "Two.")

    def test_invalid_edit_is_refused_with_a_reason(self):
        board = self.create()
        response = self.client.patch(self.scene_url(board, 0), json={"seconds": 99})
        self.assertEqual(response.status_code, 400)
        self.assertIn("seconds", response.json()["error"])

    def test_scene_list_edits_return_the_new_scene(self):
        board = self.create()
        added = self.client.post(f"{API}/boards/{board['id']}/scenes").json()
        self.assertEqual(added["scene_id"], added["scenes"][-1]["id"])
        inserted = self.client.post(f"{API}/boards/{board['id']}/scenes",
                                    json={"after": board["scenes"][0]["id"]}).json()
        self.assertEqual(inserted["scene_id"], inserted["scenes"][1]["id"])
        copied = self.client.post(self.scene_url(board, 0, "/duplicate")).json()
        self.assertEqual(copied["scenes"][1]["id"], copied["scene_id"])
        moved = self.client.post(self.scene_url(board, 0, "/move"), json={"offset": 2}).json()
        self.assertEqual(moved["scenes"][2]["id"], board["scenes"][0]["id"])
        left = self.client.delete(self.scene_url(board, 0)).json()
        self.assertNotIn(board["scenes"][0]["id"], [scene["id"] for scene in left["scenes"]])

    def test_uploads_append_replace_remove_and_refuse_the_wrong_type(self):
        board = self.create()
        url = self.scene_url(board, 0, "/media/ref_images")
        with self.picture().open("rb") as handle:
            data = self.client.post(url, files=[("files", ("a.png", handle, "image/png"))]).json()
        with self.picture("two.png").open("rb") as handle:
            data = self.client.post(url, files=[("files", ("b.png", handle.read() + b"x", "image/png"))]).json()
        images = data["scenes"][0]["ref_images"]
        self.assertEqual(len(images), 2)
        data = self.client.delete(url, params={"path": images[0]["path"]}).json()
        self.assertEqual([item["path"] for item in data["scenes"][0]["ref_images"]], [images[1]["path"]])
        refused = self.client.post(url, files=[("files", ("a.exe", b"x", "application/octet-stream"))])
        self.assertEqual(refused.status_code, 400)

    def test_motion_guide_replaces_in_place_and_refuses_stale_edits(self):
        board = self.create()
        url = self.scene_url(board, 0, "/motion-guide")

        def attach(slot, content, **fields):
            return self.client.post(url, data={"slot": slot, **fields},
                                    files={"file": ("guide.webm", content, "video/webm")})

        self.assertEqual(attach(2, b"gap").status_code, 400)
        first = attach(1, b"first").json()["scenes"][0]
        self.assertEqual(first["mode"], "Reference media")
        second = attach(2, b"second").json()["scenes"][0]
        path = first["ref_videos"][0]["path"]
        self.assertEqual(attach(1, b"stale").status_code, 400)
        self.assertEqual(attach(1, b"bad", expected_path=path, prompt="bad",
                                expected_prompt="stale").status_code, 400)
        self.assertEqual(Path(path).read_bytes(), b"first")
        result = attach(1, b"new", expected_path=path, prompt="Guide <Video 1>.\r\nKeep <Video 2>.",
                        expected_prompt=first["prompt"]).json()["scenes"][0]
        self.assertEqual(result["prompt"], "Guide <Video 1>.\nKeep <Video 2>.")
        self.assertEqual(result["ref_videos"][1], second["ref_videos"][1])
        self.assertEqual(Path(result["ref_videos"][0]["path"]).read_bytes(), b"new")

    def test_only_this_storyboards_files_are_served(self):
        board = self.create()
        with self.picture().open("rb") as handle:
            data = self.client.post(self.scene_url(board, 0, "/media/first_image"),
                                    files=[("files", ("a.png", handle, "image/png"))]).json()
        image = data["scenes"][0]["first_image"]
        self.assertEqual(self.client.get(image["url"]).status_code, 200)
        thumb = self.client.get(image["thumb"])
        self.assertEqual(thumb.status_code, 200)
        with Image.open(BytesIO(thumb.content)) as small:
            self.assertEqual(small.size, (480, 480))
        outside = self.root / "secret.txt"
        outside.write_text("secret")
        response = self.client.get(f"{API}/boards/{board['id']}/file", params={"path": str(outside)})
        self.assertEqual(response.status_code, 404)

    def test_takes_stream_in_ranges_so_players_can_seek(self):
        board = self.create()
        self.client.post(f"{API}/boards/{board['id']}/generate",
                         json={"action": "scene", "scene_id": board["scenes"][0]["id"]})
        self.wait_for_run(board)
        take = self.client.get(f"{API}/boards/{board['id']}").json()["scenes"][0]["takes"][0]
        response = self.client.get(take["video"], headers={"Range": "bytes=1-2"})
        self.assertEqual((response.status_code, response.content), (206, b"p4"))

    def test_library_pictures_are_validated(self):
        board = self.create()
        picture = self.picture("library.png")
        checked = []
        self.handlers.library = MediaLibrary(None, None, lambda path, mode: checked.append((path, mode)))
        data = self.client.put(self.scene_url(board, 0, "/media/last_image"), json={"source": str(picture)}).json()
        self.assertEqual(checked, [(str(picture), "Image")])
        self.assertTrue(data["scenes"][0]["last_image"])

    def test_manual_take_upload_library_and_overlap_routes_work_without_gpu(self):
        from tests.test_storyboard_media import make_video

        app = FastAPI()
        install_owner_cookie(app, self.store)
        checked = []
        workshop_handlers = StoryboardHandlers(StoryboardServices(
            service=lambda: self.service, generate_take=None,
            request_defaults=lambda: dict(PROFILE_VALUES), publish=lambda path, metadata: None,
        ))
        workshop_handlers.library = MediaLibrary(None, None, lambda path, mode: checked.append((path, mode)))
        install_storyboard_page(app, workshop_handlers, gpu=False)
        client = TestClient(app)

        created = client.post(f"{API}/boards", json={"name": "Manual", "story": "One.\n\n---\n\nTwo."}).json()
        board_id = created["id"]
        s1_id, s2_id = created["scenes"][0]["id"], created["scenes"][1]["id"]

        clip1 = make_video(self.root / "take1.mp4", width=320, height=192, seconds=3.5, audio=True, rate=24)
        with clip1.open("rb") as handle:
            res = client.post(f"{API}/boards/{board_id}/scenes/{s1_id}/takes",
                              files={"file": ("take1.mp4", handle, "video/mp4")})
        self.assertEqual(res.status_code, 200, res.text)
        data1 = res.json()
        t1 = data1["scenes"][0]["takes"][0]
        self.assertEqual((t1["id"], t1["source"], t1["source_name"]), (data1["take_id"], "upload", "take1.mp4"))
        self.assertEqual(data1["scenes"][0]["in_use"], t1["id"])

        clip2 = make_video(self.root / "lib2.mp4", width=320, height=192, seconds=3.5, audio=True, rate=24)
        res2 = client.put(f"{API}/boards/{board_id}/scenes/{s2_id}/takes", json={"source": str(clip2)})
        self.assertEqual(res2.status_code, 200, res2.text)
        self.assertEqual(checked, [(str(clip2), "Video")])
        data2 = res2.json()
        t2 = data2["scenes"][1]["takes"][0]
        self.assertEqual((t2["source"], t2["prefix_frames"]), ("library", 0))

        toggled = client.patch(f"{API}/boards/{board_id}/scenes/{s2_id}/takes/{t2['id']}",
                               json={"trim_overlap": True})
        self.assertEqual(toggled.status_code, 200, toggled.text)
        self.assertEqual(toggled.json()["scenes"][1]["takes"][0]["prefix_frames"], 39)

        bad_ext = client.post(f"{API}/boards/{board_id}/scenes/{s1_id}/takes",
                              files={"file": ("bad.txt", b"hello", "text/plain")})
        self.assertEqual(bad_ext.status_code, 400)

    def test_cast_needs_a_picture_and_scenes_lose_a_removed_member(self):
        board = self.create()
        url = f"{API}/boards/{board['id']}/cast"
        self.assertEqual(self.client.post(url, data={"name": "Mei"}).status_code, 400)
        with self.picture().open("rb") as handle:
            data = self.client.post(url, data={"name": "Mei"}, files={"file": ("mei.png", handle, "image/png")}).json()
        self.assertEqual(data["cast"][0]["name"], "Mei")
        self.client.patch(self.scene_url(board, 0), json={"cast": ["Mei"]})
        data = self.client.delete(f"{url}/Mei").json()
        self.assertEqual((data["cast"], data["scenes"][0]["cast"]), ([], []))

    def test_settings_captured_from_the_h3_tab_shape_new_storyboards(self):
        board = self.create()
        owner = self.store.verify_owner(self.client.cookies[COOKIE])
        self.assertEqual(self.client.post(f"{API}/boards/{board['id']}/profile").status_code, 400)
        original = self.service.load(owner, board["id"])["profile"]
        self.handlers.capture_settings(owner, {"width": 1234, "height": 640, "steps": 14}, {})
        skipped = self.client.post(f"{API}/boards/{board['id']}/profile", json={"skip_resolution": True})
        self.assertEqual(skipped.status_code, 200)
        profile = self.service.load(owner, board["id"])["profile"]
        self.assertEqual((profile["width"], profile["height"]), (original["width"], original["height"]))
        self.assertEqual(profile["steps"], 14)
        applied = self.client.post(f"{API}/boards/{board['id']}/profile")
        self.assertEqual(applied.status_code, 200)
        profile = self.service.load(owner, board["id"])["profile"]
        self.assertEqual((profile["width"], profile["height"]), (1234, 640))

    def test_a_run_finishes_in_the_background_and_reports_its_takes(self):
        board = self.create()
        started = self.client.post(f"{API}/boards/{board['id']}/generate", json={"action": "remaining"})
        self.assertEqual(started.status_code, 200, started.text)
        run = self.wait_for_run(board)
        self.assertIsNone(run["error"])
        self.assertGreater(run["revision"], 0)
        after = self.client.get(f"{API}/boards/{board['id']}").json()
        self.assertEqual(after["done"], 3)
        self.assertEqual(after["run"]["id"], run["id"])
        job = next(job for job in JOBS.records.values() if job.family == "storyboard" and job.id in JOBS.records)
        self.assertEqual(job.state, "completed")

    def test_one_take_uses_current_h3_settings_without_changing_the_storyboard(self):
        board = self.create()
        owner = self.store.verify_owner(self.client.cookies[COOKIE])
        url = f"{API}/boards/{board['id']}"
        first = board["scenes"][0]
        defaults = self.service.load(owner, board["id"])["profile"]
        seen = []

        def capture_take(values, graph, outputs):
            seen.append(values)
            yield from self.fake_take(values, graph, outputs)

        self.handlers.services = replace(self.handlers.services, generate_take=capture_take)
        self.client.post(f"{url}/generate", json={"action": "remaining"}).raise_for_status()
        self.assertIsNone(self.wait_for_run(board)["error"])
        before = self.client.get(url).json()
        self.client.patch(self.scene_url(board, 0), json={"takes_per_run": 3, "seed": 42}).raise_for_status()
        action = {"action": "scene_h3_settings", "scene_id": first["id"]}
        self.assertEqual(self.client.post(f"{url}/generate", json=action).status_code, 400)
        self.handlers.capture_settings(owner, {"width": 1024, "steps": 7}, {})
        self.client.post(f"{url}/generate", json=action).raise_for_status()
        self.assertIsNone(self.wait_for_run(board)["error"])

        after = self.client.get(url).json()
        self.assertEqual(after["done"], 3)
        self.assertEqual(after["scenes"][0]["in_use"], before["scenes"][0]["in_use"])
        self.assertEqual(after["scenes"][1:], before["scenes"][1:])
        self.assertEqual(len(after["scenes"][0]["takes"]), 2)
        variant = after["scenes"][0]["takes"][-1]
        self.assertTrue(variant["h3_settings"])
        self.assertEqual(len(seen), 4)
        self.assertEqual(
            {field: seen[-1][field] for field in ("width", "steps", "prompt", "seed")},
            {"width": 1024, "steps": 7, "prompt": "One.", "seed": 42},
        )
        saved = self.service.load(owner, board["id"])
        self.assertEqual(saved["profile"], defaults)
        take = saved["takes"][variant["id"]]
        job = JOBS.records[take["job_id"]]
        self.assertEqual(job.values()[3], take["profile_override"])
        self.assertIn(take["video"], job.outputs)

    def test_review_reads_the_selected_takes_saved_generation_settings(self):
        board = self.create()
        self.client.post(f"{API}/boards/{board['id']}/generate", json={"action": "remaining"}).raise_for_status()
        self.assertIsNone(self.wait_for_run(board)["error"])
        owner = self.store.verify_owner(self.client.cookies[COOKIE])
        saved = self.service.load(owner, board["id"])
        take_id = saved["scenes"][0]["in_use"]
        path = f"/takes/{take_id}/generation-settings"
        url = self.scene_url(board, 0, path)
        self.assertEqual(self.client.get(url).json(), {"settings": None})

        settings = {"seed": 2**63 - 1, "steps": 14, "scheduler": "beta"}
        write_snapshot(saved["takes"][take_id]["video"], {"settings": settings})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(json.loads(response.json()["settings"]), settings)
        self.assertEqual(self.client.get(self.scene_url(board, 1, path)).status_code, 404)

    def test_a_scene_that_is_not_ready_is_refused_before_the_gpu(self):
        board = self.create()
        response = self.client.post(f"{API}/boards/{board['id']}/generate",
                                    json={"action": "scene", "scene_id": board["scenes"][1]["id"]})
        self.assertEqual(response.status_code, 400)
        self.assertIn("Generate scene 1 first", response.json()["error"])

    def test_switching_a_take_asks_then_switches(self):
        board = self.create()
        url = f"{API}/boards/{board['id']}"
        self.client.post(f"{url}/generate", json={"action": "remaining"})
        self.wait_for_run(board)
        self.client.post(f"{url}/generate", json={"action": "scene", "scene_id": board["scenes"][0]["id"]})
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            first = self.client.get(url).json()["scenes"][0]
            if len(first["takes"]) == 2:
                break
            time.sleep(0.01)
        self.wait_for_run(board)
        other = first["takes"][1]["id"]
        asked = self.client.post(self.scene_url(board, 0, "/use-take"), json={"take_id": other}).json()
        self.assertIn("Scene 2 and 3 continue", asked["question"])
        self.assertNotEqual(asked["scenes"][0]["in_use"], other)
        done = self.client.post(self.scene_url(board, 0, "/use-take"), json={"take_id": other, "confirmed": True}).json()
        self.assertEqual(done["scenes"][0]["in_use"], other)
        self.assertEqual(done["scenes"][1]["state"], "outdated")
        old_take = first["takes"][0]["id"]
        self.assertEqual(done["scenes"][0]["takes"][0]["continued_by"], [2])
        after_delete = self.client.delete(self.scene_url(board, 0, f"/takes/{old_take}")).json()
        self.assertEqual([t["id"] for t in after_delete["scenes"][0]["takes"]], [other])

    def enhancing_handlers(self):
        """Handlers whose writer checks each call against the real one and keeps its settings."""
        import inspect

        from h3_ui.prompt_controller import PromptController

        signature = inspect.signature(PromptController.enhance_h3_prompt)
        calls = []

        def writer(**kwargs):
            signature.bind(None, **kwargs)
            calls.append(kwargs)
            return "Better prompt", "Prompt enhanced."

        self.handlers.services = replace(self.handlers.services, enhance_prompt=writer)
        return calls

    def test_prompt_writer_works_before_any_writer_settings_are_chosen(self):
        calls = self.enhancing_handlers()
        board = self.create()
        response = self.client.post(self.scene_url(board, 0, "/enhance"), json={"writer": {}})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["scenes"][0]["prompt"], "Better prompt")
        self.assertEqual((calls[0]["backend"], calls[0]["gemini_model"]), ("Gemini", DEFAULT_GEMINI_PROMPT_MODEL))

    def test_prompt_writer_uses_the_h3_tabs_settings_over_the_pages(self):
        calls = self.enhancing_handlers()
        board = self.create()
        owner = self.store.verify_owner(self.client.cookies[COOKIE])
        self.handlers.capture_settings(owner, {}, {"prompt_writer_backend": "OpenAI-compatible", "gemini_api_key": ""})
        self.client.post(self.scene_url(board, 0, "/enhance"),
                         json={"writer": {"prompt_writer_backend": "Gemini", "gemini_api_key": "page-key"}})
        self.assertEqual((calls[0]["backend"], calls[0]["gemini_api_key"]), ("OpenAI-compatible", "page-key"))

    def test_a_second_generate_is_refused_and_leaves_no_job_behind(self):
        board = self.create()
        url = f"{API}/boards/{board['id']}/generate"
        owner = self.store.verify_owner(self.client.cookies[COOKIE])
        release = Event()
        self.addCleanup(release.set)

        def waiting_take(values, graph, outputs):
            release.wait(timeout=10)
            yield from self.fake_take(values, graph, outputs)

        self.handlers.services = replace(self.handlers.services, generate_take=waiting_take)
        self.assertEqual(self.client.post(url, json={"action": "remaining"}).status_code, 200)
        self.assertEqual(self.client.post(url, json={"action": "remaining"}).status_code, 400)
        release.set()
        self.wait_for_run(board)
        jobs = JOBS.list_owned(owner)
        self.assertEqual(len(jobs), 1)
        self.assertIsNotNone(jobs[0].finished_at)

    def test_a_cast_name_with_a_slash_can_be_removed(self):
        board = self.create()
        url = f"{API}/boards/{board['id']}/cast"
        with self.picture().open("rb") as handle:
            self.client.post(url, data={"name": "Mei/Tan"}, files={"file": ("mei.png", handle, "image/png")})
        self.assertEqual(self.client.delete(f"{url}/Mei%2FTan").json()["cast"], [])

    def test_interrupt_stops_only_this_storyboards_job(self):
        started, release = Event(), Event()
        finish = self.fake_take

        def held(values, graph, outputs):
            started.set()
            release.wait(10)
            yield from finish(values, graph, outputs)

        self.handlers.services = replace(self.handlers.services, generate_take=held)
        board, other = self.create(), self.create()
        self.assertEqual(self.client.post(f"{API}/boards/{other['id']}/interrupt").json()["message"],
                         "This storyboard isn't generating.")
        self.client.post(f"{API}/boards/{board['id']}/generate",
                         json={"action": "scene", "scene_id": board["scenes"][0]["id"]})
        self.assertTrue(started.wait(10))
        try:
            response = self.client.post(f"{API}/boards/{board['id']}/interrupt")
            self.assertEqual(response.json()["message"], "Stopping.")
            [(family, job_id)] = self.interrupted
            self.assertEqual(family, "storyboard")
            self.assertEqual(JOBS.records[job_id].family, "storyboard")
        finally:
            release.set()
        self.wait_for_run(board)

    def test_a_take_stays_while_this_storyboard_generates(self):
        started, release = Event(), Event()
        finish = self.fake_take

        def held(values, graph, outputs):
            if started.is_set():
                started.clear()
                release.wait(10)
            yield from finish(values, graph, outputs)

        board = self.create()
        url = f"{API}/boards/{board['id']}"
        self.client.post(f"{url}/generate", json={"action": "scene", "scene_id": board["scenes"][0]["id"]})
        self.wait_for_run(board)
        take = self.client.get(url).json()["scenes"][0]["takes"][0]["id"]
        self.handlers.services = replace(self.handlers.services, generate_take=held)
        started.set()
        self.client.post(f"{url}/generate", json={"action": "scene", "scene_id": board["scenes"][0]["id"]})
        deadline = time.monotonic() + 10
        while started.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        try:
            response = self.client.delete(self.scene_url(board, 0, f"/takes/{take}"))
            self.assertEqual(response.status_code, 400)
            self.assertIn("Wait for the current run", response.json()["error"])
            # One run per storyboard of any kind, and it can't be deleted from under the run.
            joined = self.client.post(f"{url}/join", json={"include_outdated": True})
            self.assertEqual(joined.status_code, 400)
            self.assertIn("current run", joined.json()["error"])
            deleted = self.client.delete(url)
            self.assertEqual(deleted.status_code, 400)
            self.assertIn("run to finish", deleted.json()["error"])
        finally:
            release.set()
        self.wait_for_run(board)

    def test_thumbnails_follow_the_pictures_rotation(self):
        path = self.root / "rotated.jpg"
        exif = Image.Exif()
        exif[0x0112] = 6  # Shown rotated 90 degrees.
        Image.new("RGB", (800, 400)).save(path, exif=exif)
        thumbnail = _image_thumbnail(path, self.root / "thumbs")
        with Image.open(thumbnail) as image:
            self.assertGreater(image.height, image.width)

    def test_joining_runs_in_the_background_and_offers_the_video(self):
        board = self.create()
        joined = []

        def fake_render(document, destination, *, include_outdated=True, subtitle_preview=None):
            joined.append(include_outdated)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"mp4")
            return destination

        with patch.object(self.service, "render", fake_render):
            self.client.post(f"{API}/boards/{board['id']}/join", json={"include_outdated": False})
            run = self.wait_for_run(board)
        self.assertEqual(joined, [False])
        self.assertEqual(self.client.get(run["result_url"]).content, b"mp4")

    def test_export_burns_subtitles_when_requested(self):
        board = self.create()
        url = f"{API}/boards/{board['id']}/join"
        self.assertEqual(self.client.post(url, json={"export": True, "burn_subtitles": "false"}).status_code, 400)
        published = []
        self.handlers.services = replace(self.handlers.services,
                                         publish=lambda path, metadata: published.append((path, metadata)))
        with patch.object(self.service, "render", side_effect=self.fake_render) as render:
            self.assertEqual(self.client.post(url, json={"export": True, "burn_subtitles": True}).status_code, 200)
            self.assertIsNone(self.wait_for_run(board)["error"])
        self.assertIs(render.call_args.kwargs["burn_subtitles"], True)
        path, metadata = published[0]
        self.assertTrue(path.name.endswith("_subtitled.mp4"))
        self.assertIs(metadata["settings"]["burned_subtitles"], True)

    def test_subtitle_setting_and_project_action(self):
        board = self.create("A traveler says <d>[English] Scripted line.</d>")
        url = f"{API}/boards/{board['id']}"
        scene_id = board["scenes"][0]["id"]
        lines = [{"text": "Spoken line", "start": 1.0, "end": 2.0, "words": [
            {"text": "Spoken", "start": 1.0, "end": 1.4}, {"text": "line", "start": 1.5, "end": 2.0},
        ]}]

        def generate():
            response = self.client.post(f"{url}/generate", json={"action": "scene", "scene_id": scene_id})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIsNone(self.wait_for_run(board)["error"])

        with patch("h3_app.storyboard.subtitles.transcribe", return_value=lines) as transcribe:
            self.assertFalse(board["auto_subtitles"])
            generate()
            transcribe.assert_not_called()
            take = self.client.get(url).json()["scenes"][0]["takes"][0]
            self.assertIn("Scripted line.", self.client.get(take["subtitles"]).text)

            self.assertEqual(self.client.post(f"{url}/subtitles").status_code, 200)
            self.assertIsNone(self.wait_for_run(board)["error"])
            take = self.client.get(url).json()["scenes"][0]["takes"][0]
            track = self.client.get(take["subtitles"])
            self.assertIn("<c>Spoken </c><00:00:01.500><c>line</c>", track.text)
            self.assertTrue(track.headers["content-type"].startswith("text/vtt"))

            self.assertEqual(self.client.post(f"{url}/subtitles").status_code, 200)
            self.wait_for_run(board)
            transcribe.assert_called_once()

            settings = self.client.put(f"{url}/subtitle-settings", json={"auto_subtitles": True}).json()
            self.assertTrue(settings["auto_subtitles"])
            generate()
            self.assertEqual(transcribe.call_count, 2)
            takes = self.client.get(url).json()["scenes"][0]["takes"]
            self.assertIn("<c>Spoken", self.client.get(takes[1]["subtitles"]).text)

    def test_subtitle_language_is_saved_per_storyboard(self):
        board, other = self.create(), self.create()
        url = f"{API}/boards/{board['id']}"
        settings = f"{url}/subtitle-settings"
        default = self.client.get(f"{API}/boot").json()["subtitle_languages"][0]
        self.assertEqual(board["subtitle_language"], default)
        self.assertEqual(self.client.put(settings, json={"auto_subtitles": True}).status_code, 200)
        updated = self.client.put(settings, json={"subtitle_language": "French"})
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertTrue(updated.json()["auto_subtitles"])
        self.assertEqual(self.client.put(settings, json={"subtitle_language": "Klingon"}).status_code, 400)
        self.assertEqual(self.client.get(url).json()["subtitle_language"], "French")
        self.assertEqual(self.client.get(f"{API}/boards/{other['id']}").json()["subtitle_language"], default)
        copied = self.client.post(f"{url}/duplicate")
        self.assertEqual(copied.status_code, 200, copied.text)
        self.assertEqual(copied.json()["subtitle_language"], "French")

    def test_subtitle_translation_runs_parallel_batches_and_preserves_caption_order(self):
        from h3_app.storyboard.subtitles import Translation

        board = self.create("One scene.")
        url = f"{API}/boards/{board['id']}"
        scene_id = board["scenes"][0]["id"]
        self.assertEqual(self.client.post(f"{url}/generate", json={"action": "scene", "scene_id": scene_id}).status_code, 200)
        self.assertIsNone(self.wait_for_run(board)["error"])
        take = self.client.get(url).json()["scenes"][0]["takes"][0]
        owner = self.store.verify_owner(self.client.cookies.get(COOKIE))
        lines = [{"text": str(index), "start": index / 4, "end": (index + 1) / 4} for index in range(11)]
        self.service.save_subtitles(owner, board["id"], take["id"], lines)

        first_wave = Barrier(10, timeout=5)
        last_started = Event()

        def translate(translation, texts):
            index = int(texts[0])
            if index < 10:
                first_wave.wait()
                if index == 0 and not last_started.wait(timeout=5):
                    raise AssertionError("The queued batch did not start while the first batch was still running.")
            else:
                last_started.set()
            return [f"Translated {index}"]

        with (patch("h3_app.storyboard.subtitles.TRANSLATION_BATCH", 1),
              patch.object(Translation, "translate", translate)):
            document = self.service.load(owner, board["id"])
            translated = self.service.translate_subtitles(owner, board["id"], list(document["takes"].values()),
                                                          Translation("French"))

        self.assertEqual(translated[take["id"]], [f"Translated {index}" for index in range(11)])

    def test_scene_translation_can_finish_while_another_take_is_translating(self):
        from h3_app.storyboard.subtitles import Translation

        board = self.create("<d>First.</d>\n---\n<d>Second.</d>")
        url = f"{API}/boards/{board['id']}"
        self.assertEqual(self.client.post(f"{url}/generate", json={"action": "remaining"}).status_code, 200)
        self.assertIsNone(self.wait_for_run(board)["error"])
        owner = self.store.verify_owner(self.client.cookies.get(COOKIE))
        document = self.service.load(owner, board["id"])
        first, second = [document["takes"][scene["in_use"]] for scene in document["scenes"]]
        first_started, release_first = Event(), Event()

        def translate(_translation, texts):
            if texts == ["First."]:
                first_started.set()
                release_first.wait(timeout=5)
            return [f"Translated {text}" for text in texts]

        with patch.object(Translation, "translate", translate), ThreadPoolExecutor(max_workers=2) as pool:
            pending = pool.submit(self.service.translate_subtitles, owner, board["id"], [first], Translation("French"))
            try:
                self.assertTrue(first_started.wait(timeout=3))
                other = pool.submit(self.service.translate_subtitles, owner, board["id"], [second], Translation("French"))
                self.assertEqual(other.result(timeout=3), {second["id"]: ["Translated Second."]})
                self.assertFalse(pending.done())
            finally:
                release_first.set()
            self.assertEqual(pending.result(timeout=3), {first["id"]: ["Translated First."]})

    def test_subtitle_translation_is_reused_for_export_and_refreshed_when_the_source_changes(self):
        board = self.create("A traveler says <d>Original line.</d>")
        url = f"{API}/boards/{board['id']}"
        scene_id = board["scenes"][0]["id"]
        self.assertEqual(self.client.post(f"{url}/generate", json={"action": "scene", "scene_id": scene_id}).status_code, 200)
        self.assertIsNone(self.wait_for_run(board)["error"])
        take = self.client.get(url).json()["scenes"][0]["takes"][0]
        options = {"language": "French", "gemini_api_key": "test-key"}

        def translate(**overrides):
            response = self.client.post(f"{url}/subtitle-translations",
                                        json={**options, "take_ids": [take["id"]], **overrides})
            self.assertEqual(response.status_code, 200, response.text)
            return response.json()["tracks"][take["id"]]

        def reply(text):
            return {"candidates": [{"content": {"parts": [{"text": json.dumps([text])}]}}]}

        with patch("h3_app.storyboard.subtitles.gemini.Session") as session:
            generate = session.return_value.__enter__.return_value.generate
            generate.side_effect = [reply("Texte traduit."), reply("Texto traducido."), reply("Autre modèle."),
                                    reply("Flash Lite."), reply("Nouveau texte.")]
            french = translate()
            self.assertIn("Original line.\n<c.translation>Texte traduit.</c>", self.client.get(french).text)
            self.assertNotIn("Texte traduit.", self.client.get(take["subtitles"]).text)
            self.service = sb.StoryboardService(WorkspaceStore(self.store.root), lambda: self.runtime)
            restored = self.client.get(url).json()["scenes"][0]["takes"][0]
            self.assertEqual(restored["subtitle_translations"], {"French": french})
            self.assertEqual(translate(), french)
            self.assertEqual(generate.call_count, 1)
            self.assertEqual(generate.call_args.kwargs["generation_config"]["thinkingConfig"], {"thinkingLevel": "MINIMAL"})
            spanish = translate(language="Spanish")
            self.assertIn("Texto traducido.", self.client.get(spanish).text)
            self.assertEqual(translate(), french)
            self.assertEqual(generate.call_count, 2)
            self.assertEqual(generate.call_args.args[0], "gemma-4-26b-a4b-it")
            self.assertEqual(translate(model="gemma-4-31b-it"), french)
            self.assertEqual(generate.call_count, 2)
            other = translate(model="gemma-4-31b-it", force=True)
            self.assertNotEqual(other, french)
            self.assertIn("Autre modèle.", self.client.get(other).text)
            self.assertEqual(generate.call_args.args[0], "gemma-4-31b-it")
            flash = translate(model="gemini-3.5-flash-lite", force=True)
            self.assertIn("Flash Lite.", self.client.get(flash).text)
            self.assertEqual(generate.call_args.args[0], "gemini-3.5-flash-lite")
            self.assertEqual(translate(), flash)
            self.assertEqual(generate.call_count, 4)

            with patch.object(self.service, "render", return_value=self.root / "export.mp4") as render:
                self.assertEqual(self.client.post(f"{url}/join", json={"export": True, "translation": options}).status_code, 200)
                self.assertIsNone(self.wait_for_run(board)["error"])
                self.assertEqual(render.call_args.kwargs["translations"], {take["id"]: ["Flash Lite."]})
                self.assertEqual(render.call_args.kwargs["translation_language"], "French")
            self.assertEqual(generate.call_count, 4)

            owner = self.store.verify_owner(self.client.cookies.get(COOKIE))
            self.service.save_subtitles(owner, board["id"], take["id"],
                                        [{"text": "Edited.", "start": 0, "end": 1}])
            self.assertEqual(self.client.get(url).json()["scenes"][0]["takes"][0]["subtitle_translations"], {})
            self.assertNotIn("Flash Lite.", self.client.get(flash).text)
            self.assertIn("Edited.\n<c.translation>Nouveau texte.</c>", self.client.get(translate()).text)
            self.assertEqual(generate.call_count, 5)
            self.assertNotIn("test-key", json.dumps(self.service.load(owner, board["id"])))

    def wait_for_auto(self):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            auto = self.client.get(f"{API}/auto?boards=false").json()["auto"]
            if auto and not auto["active"]:
                return auto
            time.sleep(0.01)
        self.fail("Auto render never finished.")

    def fake_render(self, document, destination, *, include_outdated=True, burn_subtitles=False):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"mp4")
        return destination

    def test_auto_render_generates_and_exports_each_selected_storyboard_in_turn(self):
        first, second, unselected = self.create(), self.create("Alpha.\n\n---\n\nBeta."), self.create()
        published = []
        self.handlers.services = replace(self.handlers.services,
                                         publish=lambda path, metadata: published.append(metadata["storyboard"]["id"]))
        listed = {row["id"]: row for row in self.client.get(f"{API}/auto").json()["boards"]}
        self.assertEqual((listed[second["id"]]["pending"], listed[second["id"]]["needs_input"]), (2, []))
        with patch.object(self.service, "render", self.fake_render):
            started = self.client.post(f"{API}/auto", json={"ids": [first["id"], second["id"]]})
            self.assertEqual(started.status_code, 200, started.text)
            again = self.client.post(f"{API}/auto", json={"ids": [unselected["id"]]})
            auto = self.wait_for_auto()
        self.assertEqual(again.status_code, 400)
        self.assertEqual([item["state"] for item in auto["items"]], ["exported", "exported"])
        self.assertEqual(published, [first["id"], second["id"]])
        self.assertEqual(self.client.get(f"{API}/boards/{second['id']}").json()["done"], 2)
        self.assertEqual(self.client.get(f"{API}/boards/{unselected['id']}").json()["done"], 0)
        self.assertEqual(self.client.get(f"{API}/boot").json()["auto"]["id"], auto["id"])

    def test_auto_retry_rebuilds_continuations_without_reviewing_obsolete_takes(self):
        board = self.create()
        with (
            patch.object(self.service, "render", side_effect=self.fake_render) as render,
            patch("h3_ui.storyboard.auto.decisions.key_or_none", return_value="key"),
            patch("h3_ui.storyboard.auto.media_review.review", return_value={"status": "done", "score": 30}) as review,
        ):
            response = self.client.post(f"{API}/auto", json={"ids": [board["id"]], "qc_retry": True})
            self.assertEqual(response.status_code, 200, response.text)
            auto = self.wait_for_auto()
        self.assertEqual(auto["items"][0]["state"], "exported", auto)
        self.assertEqual(review.call_count, 1)
        document = render.call_args.args[0]
        self.assertEqual(sb.pending_scenes(document), [])
        self.assertEqual([len(scene["takes"]) for scene in document["scenes"]], [2, 2, 2])

    def test_edit_during_auto_retry_preserves_selection_and_skips_export(self):
        board = self.create("One.")
        calls = []

        def generate(values, graph, outputs):
            calls.append(graph)
            if len(calls) == 2:
                self.service.update_scene("editor", board["id"], board["scenes"][0]["id"], prompt="Edited.")
            yield from self.fake_take(values, graph, outputs)

        self.handlers.services = replace(self.handlers.services, generate_take=generate)
        with (
            patch.object(self.service, "render") as render,
            patch("h3_ui.storyboard.auto.decisions.key_or_none", return_value="key"),
            patch("h3_ui.storyboard.auto.media_review.review", return_value={"status": "done", "score": 35}),
        ):
            self.client.post(f"{API}/auto", json={"ids": [board["id"]], "qc_retry": True})
            auto = self.wait_for_auto()
        self.assertEqual(auto["items"][0]["state"], "failed", auto)
        render.assert_not_called()
        scene = self.service.load("editor", board["id"])["scenes"][0]
        self.assertEqual(len(scene["takes"]), 2)
        self.assertEqual(scene["in_use"], scene["takes"][0])
        self.assertEqual(scene["prompt"], "Edited.")

    def test_auto_retry_failure_skips_export_and_keeps_next_board(self):
        first, second = self.create("One."), self.create("Two.")
        calls = []

        def generate(values, graph, outputs):
            calls.append(graph)
            if len(calls) == 2:
                raise RuntimeError("Retry failed")
            yield from self.fake_take(values, graph, outputs)

        self.handlers.services = replace(self.handlers.services, generate_take=generate)
        with (
            patch.object(self.service, "render", side_effect=self.fake_render) as render,
            patch("h3_ui.storyboard.auto.decisions.key_or_none", return_value="key"),
            patch("h3_ui.storyboard.auto.media_review.review", side_effect=[
                {"status": "done", "score": 30}, {"status": "done", "score": 90},
            ]),
        ):
            self.client.post(f"{API}/auto", json={"ids": [first["id"], second["id"]], "qc_retry": True})
            auto = self.wait_for_auto()
        self.assertEqual([item["state"] for item in auto["items"]], ["failed", "exported"], auto)
        self.assertIn("Retry failed", auto["items"][0]["detail"])
        self.assertEqual(render.call_count, 1)

    def test_auto_render_does_not_export_a_storyboard_with_scenes_that_need_input(self):
        blocked, ready = self.create(), self.create("Alpha.")
        self.client.patch(self.scene_url(blocked, 1), json={"prompt": ""})
        published = []
        self.handlers.services = replace(self.handlers.services,
                                         publish=lambda path, metadata: published.append(metadata["storyboard"]["id"]))
        listed = {row["id"]: row for row in self.client.get(f"{API}/auto").json()["boards"]}
        self.assertEqual(listed[blocked["id"]]["needs_input"], [2])
        self.assertEqual((listed[blocked["id"]]["runnable"], listed[ready["id"]]["runnable"]), (1, 1))
        with patch.object(self.service, "render", self.fake_render):
            self.client.post(f"{API}/auto", json={"ids": [blocked["id"], ready["id"]]})
            auto = self.wait_for_auto()
        self.assertEqual([item["state"] for item in auto["items"]], ["incomplete", "exported"])
        self.assertIn("scene 2, 3", auto["items"][0]["detail"])
        self.assertEqual(published, [ready["id"]])
        self.assertEqual(self.client.get(f"{API}/boards/{blocked['id']}").json()["done"], 1)

    def test_stopping_auto_render_interrupts_the_current_storyboard_and_skips_the_rest(self):
        started, release = Event(), Event()
        finish = self.fake_take

        def held(values, graph, outputs):
            started.set()
            release.wait(10)
            yield from finish(values, graph, outputs)

        self.handlers.services = replace(self.handlers.services, generate_take=held)
        first, second = self.create(), self.create()
        self.client.post(f"{API}/auto", json={"ids": [first["id"], second["id"]]})
        self.assertTrue(started.wait(10))
        try:
            deadline = time.monotonic() + 10
            while (self.client.get(f"{API}/boards/{first['id']}/run").json()["run"] or {}).get("status", "").startswith(
                    "Waiting") and time.monotonic() < deadline:
                time.sleep(0.01)
            stopped = self.client.post(f"{API}/auto/stop").json()
            self.assertTrue(stopped["auto"]["stopping"])
            self.assertEqual([family for family, _ in self.interrupted], ["storyboard"])
        finally:
            release.set()
        auto = self.wait_for_auto()
        self.assertEqual([item["state"] for item in auto["items"]], ["stopped", "stopped"])
        self.assertEqual(self.client.get(f"{API}/boards/{second['id']}").json()["done"], 0)

    def test_page_and_assets_are_served(self):
        html = self.client.get("/storyboard/").text
        self.assertLess(html.index("/page-common/theme.js"), html.index("app.css"))
        self.assertEqual(self.client.get("/page-common/theme.js").status_code, 200)
        self.assertIn("app.js", self.client.get("/storyboard/").text)
        self.assertEqual(self.client.get("/storyboard/app.js").status_code, 200)
        self.assertEqual(self.client.get("/storyboard/app.css").status_code, 200)
        self.assertEqual(self.client.get("/storyboard/other.txt").status_code, 404)

    def test_clear_history_takes_removes_unused_takes_and_preserves_in_use_and_branches(self):
        created = self.create("Scene one.")
        board_id = created["id"]
        scene_id = created["scenes"][0]["id"]
        self.ok_board = self.client.patch(
            f"{API}/boards/{board_id}/scenes/{scene_id}",
            json={"prompt": "Shot prompt"},
        )
        self.assertEqual(self.ok_board.status_code, 200)

        def add_take(tid: str) -> Path:
            vid = self.service.output_path(f"{self.service.take_prefix(board_id, scene_id, tid)}.mp4")
            vid.parent.mkdir(parents=True, exist_ok=True)
            vid.write_bytes(f"video-{tid}".encode())
            lat = self.service.output_path(f"{self.service.take_prefix(board_id, scene_id, tid)}.safetensors")
            write_latent(lat)
            board = self.service.load(created_owner, board_id)
            self.service.record_take(
                created_owner, board_id, scene_id, tid,
                video=str(vid), latents={"latent": str(lat), "prefix_frames": 39}, seed=1,
                inputs=sb.model.scene_inputs(board, 0),
            )
            return vid

        created_owner = self.store.verify_owner(self.client.cookies[COOKIE])
        vid_branch_only = add_take("tk_branch")

        # Duplicate board while only tk_branch exists on it, then add tk_old + tk_cur on the original.
        self.service.use_take(created_owner, board_id, scene_id, "tk_branch")
        dup = self.client.post(f"{API}/boards/{board_id}/duplicate")
        self.assertEqual(dup.status_code, 200, dup.text)
        dup_id = dup.json()["id"]

        vid_old = add_take("tk_old")
        vid_cur = add_take("tk_cur")
        self.service.use_take(created_owner, board_id, scene_id, "tk_cur")
        published = self.runtime.output_dir / "h3" / "Chase_media.mp4"
        published.parent.mkdir(parents=True, exist_ok=True)
        published.write_bytes(b"media-export")

        res = self.client.post(f"{API}/boards/{board_id}/clear-history-takes")
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual(data["outcome"]["removed_takes"], 2)
        self.assertEqual(data["outcome"]["kept_takes"], 1)
        self.assertEqual([t["id"] for t in data["scenes"][0]["takes"]], ["tk_cur"])
        self.assertEqual(data["scenes"][0]["in_use"], "tk_cur")
        self.assertEqual(set(self.service.load(created_owner, board_id)["takes"].keys()), {"tk_cur"})
        self.assertFalse(vid_old.exists())
        self.assertTrue(vid_cur.is_file())
        # Shared with duplicated board so its video file remains intact.
        self.assertTrue(vid_branch_only.is_file())
        self.assertTrue(published.is_file())
        self.assertIn("tk_branch", self.service.load(created_owner, dup_id)["takes"])

    def test_prune_board_history_takes_clears_dangling_in_use_and_system_clear_respects_active_run(self):
        from h3_app.errors import H3Error
        from h3_app.take_cleanup import clear_local_project_history_takes

        created = self.create("Scene one.")
        board_id = created["id"]
        owner = self.store.verify_owner(self.client.cookies[COOKIE])

        # Dangling scene["in_use"] pointing at a missing take ID should be cleared cleanly.
        def corrupt_in_use(doc):
            doc["scenes"][0]["in_use"] = "missing_take_id"

        self.service.change(owner, board_id, corrupt_in_use)
        res = self.client.post(f"{API}/boards/{board_id}/clear-history-takes")
        self.assertEqual(res.status_code, 200, res.text)
        self.assertIsNone(res.json()["scenes"][0]["in_use"])

        # While a page run is active on this storyboard, system-level clear must refuse too.
        self.release = Event()
        try:
            started = self.client.post(
                f"{API}/boards/{board_id}/generate",
                json={"action": "scene", "scene_id": created["scenes"][0]["id"]},
            )
            self.assertEqual(started.status_code, 200)
            with self.assertRaisesRegex(H3Error, "Wait for this storyboard's run"):
                clear_local_project_history_takes("storyboard", board_id, store=self.store, runtime=self.runtime)
        finally:
            self.release.set()
            for _ in range(100):
                run = self.client.get(f"{API}/boards/{board_id}/run").json()["run"]
                if not run or not run["active"]:
                    break
                time.sleep(0.02)

    def test_send_take_to_remake_validates_and_delivers_take_to_remake_pulse(self):
        from types import SimpleNamespace
        from tests.test_storyboard_media import make_video
        from h3_ui.engines.feature import EngineDeps
        from h3_ui.engines.remake import RemakeHandlers
        from h3_ui.remake_page import install_remake_page

        self.assertFalse(self.client.get(f"{API}/boot").json()["remake"])
        board = self.create("One scene.")
        board_id = board["id"]
        scene_id = board["scenes"][0]["id"]
        clip = make_video(self.root / "take.mp4", width=320, height=192, seconds=4.0, audio=True, rate=24)
        added = self.client.post(
            f"{API}/boards/{board_id}/scenes/{scene_id}/takes",
            files={"file": ("take.mp4", clip.read_bytes(), "video/mp4")},
        ).json()
        take_id = added["take_id"]
        refused = self.client.post(f"{API}/boards/{board_id}/scenes/{scene_id}/takes/{take_id}/send-to-remake")
        self.assertEqual(refused.status_code, 400)

        remake_handlers = RemakeHandlers(EngineDeps(
            runtime_config=lambda: self.runtime, generation_services=lambda: None, stage_file=None, interrupt=None,
        ))
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_storyboard_page(app, self.handlers, gpu=True, remake=remake_handlers.receive_source)
        install_remake_page(app, remake_handlers, gpu=True)
        client = TestClient(app)

        self.assertTrue(client.get(f"{API}/boot").json()["remake"])
        sent = client.post(f"{API}/boards/{board_id}/scenes/{scene_id}/takes/{take_id}/send-to-remake")
        self.assertEqual(sent.status_code, 200, sent.text)
        self.assertEqual(sent.json(), {"ok": True, "url": "/remake/"})

        pulled = client.get("/remake/api/pulse").json()["incoming_source"]
        self.assertEqual(pulled["name"], "Chase - Scene 1 Take 1")
        self.assertTrue(Path(pulled["path"]).is_file())
        # Original storyboard take video stays intact
        owner = self.store.verify_owner(client.cookies[COOKIE])
        take_video = Path(self.service.load(owner, board_id)["takes"][take_id]["video"])
        self.assertTrue(take_video.is_file())

        # Missing take or media scene is refused
        missing = client.post(f"{API}/boards/{board_id}/scenes/{scene_id}/takes/nope/send-to-remake")
        self.assertEqual(missing.status_code, 400)
        media_board = client.post(f"{API}/boards/{board_id}/scenes", json={"kind": "media"}).json()
        media_scene_id = media_board["scene_id"]
        refused_media = client.post(
            f"{API}/boards/{board_id}/scenes/{media_scene_id}/takes/{take_id}/send-to-remake"
        )
        self.assertEqual(refused_media.status_code, 400)

    def test_send_take_to_remake_reports_missing_ffprobe_as_400_instead_of_500(self):
        from tests.test_storyboard_media import make_video
        from h3_ui.engines.feature import EngineDeps
        from h3_ui.engines.remake import RemakeHandlers, _probe_source

        board = self.create("One scene.")
        board_id = board["id"]
        scene_id = board["scenes"][0]["id"]
        clip = make_video(self.root / "take.mp4", width=320, height=192, seconds=4.0, audio=True, rate=24)
        added = self.client.post(
            f"{API}/boards/{board_id}/scenes/{scene_id}/takes",
            files={"file": ("take.mp4", clip.read_bytes(), "video/mp4")},
        ).json()
        take_id = added["take_id"]

        remake_handlers = RemakeHandlers(EngineDeps(
            runtime_config=lambda: self.runtime, generation_services=lambda: None, stage_file=None, interrupt=None,
        ))
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_storyboard_page(app, self.handlers, gpu=False, remake=remake_handlers.receive_source)
        client = TestClient(app)

        _probe_source.cache_clear()
        with patch(
            "h3_app.media_tools.run_media_process",
            side_effect=FileNotFoundError(2, "No such file or directory", "ffprobe"),
        ):
            response = client.post(f"{API}/boards/{board_id}/scenes/{scene_id}/takes/{take_id}/send-to-remake")
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("ffprobe", response.json()["error"].lower())

    def _wav(self, name="voice.wav"):
        import wave

        path = self.root / name
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00\x00" * 1600)
        return path

    def test_project_media_library_reuses_images_videos_audio_and_cast_without_global_library(self):
        from tests.test_storyboard_media import make_video

        self.assertIsNone(self.handlers.library)
        board = self.create("One.\n\n---\n\nTwo.")
        other_board = self.create("Other.")
        board_id = board["id"]
        s0_url = self.scene_url(board, 0)
        s1_url = self.scene_url(board, 1)

        with self.picture("hero.png").open("rb") as handle:
            res = self.client.post(f"{s0_url}/media/ref_images", files=[("files", ("hero.png", handle, "image/png"))])
        self.assertEqual(res.status_code, 200, res.text)
        scene0_img = res.json()["scenes"][0]["ref_images"][0]["path"]

        clip = make_video(self.root / "ref.mp4", width=320, height=192, seconds=2.0, audio=True, rate=24)
        with clip.open("rb") as handle:
            res = self.client.post(f"{s0_url}/media/ref_videos", files=[("files", ("ref.mp4", handle, "video/mp4"))])
        self.assertEqual(res.status_code, 200, res.text)
        scene0_vid = res.json()["scenes"][0]["ref_videos"][0]["path"]

        wav = self._wav("ref.wav")
        with wav.open("rb") as handle:
            res = self.client.post(f"{s0_url}/media/ref_audios", files=[("files", ("ref.wav", handle, "audio/wav"))])
        self.assertEqual(res.status_code, 200, res.text)
        scene0_aud = res.json()["scenes"][0]["ref_audios"][0]["path"]

        with self.picture("mei.png").open("rb") as handle:
            cast_res = self.client.post(f"{API}/boards/{board_id}/cast",
                                        data={"name": "Mei"},
                                        files={"file": ("mei.png", handle, "image/png")})
        self.assertEqual(cast_res.status_code, 200, cast_res.text)
        cast_img = cast_res.json()["cast"][0]["path"]

        # Reuse project assets across scene 2 slots (images, cast picture, video, audio).
        r_img = self.client.put(f"{s1_url}/media/ref_images", json={"source": scene0_img, "scope": "project"})
        self.assertEqual(r_img.status_code, 200, r_img.text)
        self.assertEqual([m["path"] for m in r_img.json()["scenes"][1]["ref_images"]], [scene0_img])

        r_first = self.client.put(f"{s1_url}/media/first_image", json={"source": cast_img, "scope": "project"})
        self.assertEqual(r_first.status_code, 200, r_first.text)
        self.assertTrue(r_first.json()["scenes"][1]["first_image"]["path"])

        r_last = self.client.put(f"{s1_url}/media/last_image", json={"source": scene0_img, "scope": "project"})
        self.assertEqual(r_last.status_code, 200, r_last.text)
        self.assertEqual(r_last.json()["scenes"][1]["last_image"]["path"], scene0_img)

        r_vid = self.client.put(f"{s1_url}/media/ref_videos", json={"source": scene0_vid, "scope": "project"})
        self.assertEqual(r_vid.status_code, 200, r_vid.text)
        self.assertEqual([m["path"] for m in r_vid.json()["scenes"][1]["ref_videos"]], [scene0_vid])

        r_aud = self.client.put(f"{s1_url}/media/ref_audios", json={"source": scene0_aud, "scope": "project"})
        self.assertEqual(r_aud.status_code, 200, r_aud.text)
        self.assertEqual([m["path"] for m in r_aud.json()["scenes"][1]["ref_audios"]], [scene0_aud])

        # Reuse project image as a new Cast member, and project video in a Media scene & manual take.
        r_cast = self.client.post(f"{API}/boards/{board_id}/cast",
                                  data={"name": "Kai", "source": scene0_img, "scope": "project"})
        self.assertEqual(r_cast.status_code, 200, r_cast.text)
        self.assertEqual([c["name"] for c in r_cast.json()["cast"]], ["Mei", "Kai"])

        media_scene = self.client.post(f"{API}/boards/{board_id}/scenes", json={"kind": "media"}).json()
        media_scene_id = media_scene["scene_id"]
        r_mvid = self.client.put(f"{API}/boards/{board_id}/scenes/{media_scene_id}/video",
                                 json={"source": scene0_vid, "scope": "project"})
        self.assertEqual(r_mvid.status_code, 200, r_mvid.text)
        self.assertEqual(r_mvid.json()["scenes"][-1]["video"]["clip"]["path"], scene0_vid)

        r_take = self.client.put(f"{s1_url}/takes", json={"source": scene0_vid, "scope": "project"})
        self.assertEqual(r_take.status_code, 200, r_take.text)
        self.assertEqual(r_take.json()["scenes"][1]["takes"][0]["source"], "library")

        # Reject invalid scope, non-project files, another board's files, and mismatched types.
        self.assertEqual(
            self.client.put(f"{s1_url}/media/ref_images", json={"source": scene0_img, "scope": "external"}).status_code,
            400,
        )
        outside = self.picture("outside.png")
        self.assertEqual(
            self.client.put(f"{s1_url}/media/ref_images", json={"source": str(outside), "scope": "project"}).status_code,
            400,
        )
        with self.picture("other_board.png").open("rb") as handle:
            other_res = self.client.post(
                f"{self.scene_url(other_board, 0)}/media/ref_images",
                files=[("files", ("other_board.png", handle, "image/png"))],
            ).json()
        other_img = other_res["scenes"][0]["ref_images"][0]["path"]
        self.assertEqual(
            self.client.put(f"{s1_url}/media/ref_images", json={"source": other_img, "scope": "project"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.put(f"{s1_url}/media/ref_images", json={"source": scene0_aud, "scope": "project"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.put(f"{s1_url}/media/ref_audios", json={"source": scene0_img, "scope": "project"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.put(f"{s1_url}/media/ref_videos", json={"source": scene0_img, "scope": "project"}).status_code,
            400,
        )

    def test_global_library_supports_images_videos_and_audio_for_scene_media(self):
        from types import SimpleNamespace
        from h3_app.gallery_store import AssetPage
        from tests.test_storyboard_media import make_video

        board = self.create("One.")
        s0_url = self.scene_url(board, 0)
        vid = make_video(self.root / "global.mp4", width=320, height=192, seconds=2.0, audio=True, rate=24)
        aud = self._wav("global.wav")
        checked = []

        class FakeIndex:
            versions = {"Image": 1, "Video": 2, "Audio": 3}

            def inventory(self, mode, query="", limit=24):
                return (mode, query, limit)

        def refresh_page(mode, limit, paths=None):
            if mode == "Audio":
                return AssetPage.from_scan(
                    [(str(self.root / "aud_thumb.png"), "Voice · global.wav")],
                    [str(aud)],
                    1,
                    limit,
                    "audio files",
                )
            return AssetPage.from_scan([], [], 0, limit, mode.lower() + "s")

        self.handlers.library = MediaLibrary(FakeIndex(), refresh_page, lambda path, mode: checked.append((path, mode)))

        audio_list = self.client.get(f"{API}/library", params={"kind": "audio"})
        self.assertEqual(audio_list.status_code, 200, audio_list.text)
        self.assertEqual(audio_list.json()["items"][0]["path"], str(aud))
        self.assertEqual(self.client.get(f"{API}/library", params={"kind": "other"}).status_code, 400)

        r_vid = self.client.put(f"{s0_url}/media/ref_videos", json={"source": str(vid)})
        self.assertEqual(r_vid.status_code, 200, r_vid.text)
        self.assertEqual(len(r_vid.json()["scenes"][0]["ref_videos"]), 1)

        r_aud = self.client.put(f"{s0_url}/media/ref_audios", json={"source": str(aud)})
        self.assertEqual(r_aud.status_code, 200, r_aud.text)
        self.assertEqual(len(r_aud.json()["scenes"][0]["ref_audios"]), 1)
        self.assertEqual(checked, [(str(vid), "Video"), (str(aud), "Audio")])

    def test_shared_board_active_run_is_visible_and_blocks_mutations_from_another_browser(self):
        started, release = Event(), Event()
        finish = self.fake_take

        def held(values, graph, outputs):
            started.set()
            release.wait(10)
            yield from finish(values, graph, outputs)

        self.handlers.services = replace(self.handlers.services, generate_take=held)
        board = self.create("One.\n\n---\n\nTwo.")
        second_client = TestClient(self.client.app)
        self.client.post(f"{API}/boards/{board['id']}/generate", json={"action": "remaining"})
        self.assertTrue(started.wait(10))
        try:
            other_view = second_client.get(f"{API}/boards/{board['id']}").json()
            self.assertTrue(other_view["run"]["active"])
            refused = second_client.delete(f"{API}/boards/{board['id']}")
            self.assertEqual(refused.status_code, 400)
            self.assertIn("run to finish", refused.json()["error"])
        finally:
            release.set()
        self.wait_for_run(board)

    def test_stop_after_scene_finishes_current_scene_and_pauses_queue(self):
        first_started, release_first = Event(), Event()
        finish = self.fake_take
        calls = []

        def paced(values, graph, outputs):
            calls.append(values["prompt"])
            if len(calls) == 1:
                first_started.set()
                release_first.wait(10)
            yield from finish(values, graph, outputs)

        self.handlers.services = replace(self.handlers.services, generate_take=paced)
        board = self.create("One.\n\n---\n\nTwo.\n\n---\n\nThree.")
        self.client.post(f"{API}/boards/{board['id']}/generate", json={"action": "remaining"}).raise_for_status()
        self.assertTrue(first_started.wait(10))
        try:
            stop_res = self.client.post(f"{API}/boards/{board['id']}/stop-after-scene")
            self.assertEqual(stop_res.status_code, 200, stop_res.text)
            self.assertTrue(stop_res.json()["run"].get("stop_after_current"))
        finally:
            release_first.set()
        run = self.wait_for_run(board)
        self.assertIsNone(run["error"])
        self.assertEqual(calls, ["One."])
        after = self.client.get(f"{API}/boards/{board['id']}").json()
        self.assertEqual(after["done"], 1)
        self.assertEqual(len(after["queue"]), 2)

    def test_cast_update_version_restore_delete_storage_and_soundstage_import_routes(self):
        board = self.create("One.\n\n---\n\nTwo.")
        board_id = board["id"]
        with self.picture("mei.png").open("rb") as handle:
            self.client.post(f"{API}/boards/{board_id}/cast", data={"name": "Mei"},
                             files={"file": ("mei.png", handle, "image/png")}).raise_for_status()
        self.client.patch(self.scene_url(board, 0), json={"mode": sb.REFERENCES, "cast": ["Mei"]}).raise_for_status()
        with self.picture("mei2.png").open("rb") as handle:
            renamed = self.client.patch(
                f"{API}/boards/{board_id}/cast/Mei",
                data={"new_name": "Mei Lin"},
                files={"file": ("mei2.png", handle, "image/png")},
            )
        self.assertEqual(renamed.status_code, 200, renamed.text)
        self.assertEqual(renamed.json()["cast"][0]["name"], "Mei Lin")
        self.assertEqual(renamed.json()["scenes"][0]["cast"], ["Mei Lin"])

        saved = self.client.post(f"{API}/boards/{board_id}/versions", json={"label": "V1"}).json()
        ver_id = saved["versions"][0]["id"]
        self.assertEqual(saved["versions"][0]["scenes"], 2)
        self.assertIsNotNone(saved["versions"][0]["created"])
        self.client.post(f"{API}/boards/{board_id}/scenes").raise_for_status()
        restored = self.client.post(f"{API}/boards/{board_id}/versions/{ver_id}/restore")
        self.assertEqual(restored.status_code, 200, restored.text)
        self.assertEqual(len(restored.json()["scenes"]), 2)
        deleted_ver = self.client.delete(f"{API}/boards/{board_id}/versions/{ver_id}")
        self.assertEqual(deleted_ver.status_code, 200, deleted_ver.text)
        self.assertEqual(deleted_ver.json()["versions"], [])

        storage = self.client.get(f"{API}/boards/{board_id}/storage")
        self.assertEqual(storage.status_code, 200, storage.text)
        self.assertIn("total_bytes", storage.json())

        # Soundstage listing and 1-click import route
        self.store.save_soundstage_project("Night Train", {
            "title": "Night Train",
            "visual_plan": {"plan": {"shots": [
                {"beat": "Departure", "prompt": "Train leaves the station in rain.", "seconds": 7, "transition": "cut"},
            ]}},
        })
        ss_list = self.client.get(f"{API}/soundstage-projects").json()["projects"]
        self.assertEqual([p["name"] for p in ss_list], ["Night Train"])
        imported = self.client.post(f"{API}/boards/from-soundstage", json={"project": "Night Train", "seconds": 8})
        self.assertEqual(imported.status_code, 200, imported.text)
        self.assertEqual(imported.json()["name"], "Night Train")
        self.assertEqual(imported.json()["scenes"][0]["seconds"], 7)

    def test_previous_ending_frame_and_use_previous_frame_route(self):
        from tests.test_storyboard_media import make_video

        board = self.create("One.\n\n---\n\nTwo.")
        board_id = board["id"]
        s0_id, s1_id = board["scenes"][0]["id"], board["scenes"][1]["id"]
        clip = make_video(self.root / "s0.mp4", width=320, height=192, seconds=3.5, audio=True, rate=24)
        with clip.open("rb") as handle:
            added = self.client.post(f"{API}/boards/{board_id}/scenes/{s0_id}/takes",
                                     files={"file": ("s0.mp4", handle, "video/mp4")}).json()
        prev_url = added["scenes"][1]["previous_ending"]
        self.assertTrue(prev_url and "/thumb-previous-ending?" in prev_url)
        still = self.client.get(prev_url)
        self.assertEqual(still.status_code, 200)
        self.assertEqual(still.headers["content-type"], "image/jpeg")

        switched = self.client.post(f"{API}/boards/{board_id}/scenes/{s1_id}/use-previous-frame")
        self.assertEqual(switched.status_code, 200, switched.text)
        s1 = switched.json()["scenes"][1]
        self.assertEqual((s1["link"], s1["mode"]), ("cut", sb.FRAMES))
        self.assertTrue(s1["first_image"])

    def test_mark_take_current_accepts_outdated_selected_take_and_enforces_predecessor(self):
        from tests.test_storyboard_media import make_video

        board = self.create("One.\n\n---\n\nTwo.")
        board_id = board["id"]
        s0_id, s1_id = board["scenes"][0]["id"], board["scenes"][1]["id"]
        owner = self.store.verify_owner(self.client.cookies[COOKIE])
        clip0 = make_video(self.root / "s0_curr.mp4", width=320, height=192, seconds=4.0, audio=True, rate=24)
        clip0_alt = make_video(self.root / "s0_alt.mp4", width=320, height=192, seconds=4.0, audio=True, rate=24)
        clip1 = make_video(self.root / "s1_curr.mp4", width=320, height=192, seconds=4.0, audio=True, rate=24)
        t0 = self.client.post(
            f"{API}/boards/{board_id}/scenes/{s0_id}/takes",
            files={"file": ("s0.mp4", clip0.read_bytes(), "video/mp4")},
        ).json()["take_id"]
        t0_alt = self.client.post(
            f"{API}/boards/{board_id}/scenes/{s0_id}/takes",
            files={"file": ("s0_alt.mp4", clip0_alt.read_bytes(), "video/mp4")},
        ).json()["take_id"]
        t1 = self.client.post(
            f"{API}/boards/{board_id}/scenes/{s1_id}/takes",
            files={"file": ("s1.mp4", clip1.read_bytes(), "video/mp4")},
        ).json()["take_id"]

        # Simulate a slight storyboard render-settings change making both scenes outdated.
        def tweak_profile(doc):
            doc["profile"]["steps"] = int(doc["profile"].get("steps", 8)) + 2
            doc["queue"] = [s0_id, s1_id]

        self.service.change(owner, board_id, tweak_profile)
        stale = self.client.get(f"{API}/boards/{board_id}").json()
        self.assertEqual(stale["scenes"][0]["state"], sb.OUTDATED)
        self.assertEqual(stale["scenes"][1]["state"], sb.OUTDATED)
        self.assertFalse(stale["scenes"][1]["previous_done"])

        # Cannot mark an unselected take or a flow scene whose predecessor isn't done.
        not_selected = self.client.post(f"{API}/boards/{board_id}/scenes/{s0_id}/takes/{t0_alt}/mark-current")
        self.assertEqual(not_selected.status_code, 400)
        blocked_flow = self.client.post(f"{API}/boards/{board_id}/scenes/{s1_id}/takes/{t1}/mark-current")
        self.assertEqual(blocked_flow.status_code, 400)
        self.assertIn("Scene 1", blocked_flow.json()["error"])

        # Marking scene 1's selected take up to date clears it from the queue and unblocks scene 2.
        marked0 = self.client.post(f"{API}/boards/{board_id}/scenes/{s0_id}/takes/{t0}/mark-current")
        self.assertEqual(marked0.status_code, 200, marked0.text)
        data0 = marked0.json()
        self.assertEqual(data0["scenes"][0]["state"], sb.DONE)
        self.assertEqual(data0["scenes"][1]["state"], sb.OUTDATED)
        self.assertTrue(data0["scenes"][1]["previous_done"])
        self.assertEqual(data0["queue"], [s1_id])

        # Now scene 2's selected take can also be marked up to date.
        marked1 = self.client.post(f"{API}/boards/{board_id}/scenes/{s1_id}/takes/{t1}/mark-current")
        self.assertEqual(marked1.status_code, 200, marked1.text)
        data1 = marked1.json()
        self.assertEqual(data1["scenes"][1]["state"], sb.DONE)
        self.assertEqual(data1["queue"], [])

        # A subsequent edit to scene 1 marks it outdated again.
        edited = self.client.patch(
            f"{API}/boards/{board_id}/scenes/{s0_id}",
            json={"prompt": "One revised."},
        )
        self.assertEqual(edited.status_code, 200, edited.text)
        self.assertEqual(edited.json()["scenes"][0]["state"], sb.OUTDATED)

    def test_subtitle_studio_hymt_translation_cue_edits_and_downloads(self):
        from h3_app.burned_subtitles import Line, ass_subtitles
        from h3_app.storyboard import subtitles as sb_subtitles
        from tests.test_storyboard_media import make_video

        # 1. Boot advertises Hy-MT2 and Gemini translators.
        boot = self.client.get(f"{API}/boot").json()
        translator_keys = [item["key"] for item in boot["subtitle_translators"]]
        self.assertIn("hymt", translator_keys)
        self.assertIn("gemini", translator_keys)

        # 2. Create a board with dialogue and an uploaded take.
        created = self.create("Rainy pier. <d>Hello harbor.</d> <d>Meet me soon.</d>")
        board_id = created["id"]
        scene_id = created["scenes"][0]["id"]
        owner = self.store.verify_owner(self.client.cookies[COOKIE])
        clip_path = make_video(self.root / "sub_clip.mp4", width=320, height=192, seconds=4.0, audio=True, rate=24)
        uploaded = self.client.post(
            f"{API}/boards/{board_id}/scenes/{scene_id}/takes",
            files={"file": ("sub_clip.mp4", clip_path.read_bytes(), "video/mp4")},
        ).json()
        take_id = uploaded["take_id"]

        # Prompt-estimated captions show subtitle_source == "prompt" and subtitle_analyzed == False.
        board = self.client.get(f"{API}/boards/{board_id}").json()
        take_payload = board["scenes"][0]["takes"][0]
        self.assertEqual(take_payload["subtitle_source"], "prompt")
        self.assertEqual(take_payload["subtitle_count"], 2)
        self.assertFalse(take_payload["subtitle_analyzed"])

        # 3. Hy-MT2 translation routes through dubbing.tools.run("translate", ...) with context support.
        calls = []
        def fake_tools_run(op, payload, runtime, **kwargs):
            calls.append((op, payload))
            return {"texts": ["こんにちは港。", "すぐ会いましょう。"]}

        with patch("h3_app.dubbing.tools.run", side_effect=fake_tools_run):
            res = self.client.post(
                f"{API}/boards/{board_id}/subtitle-translations",
                json={
                    "language": "Japanese",
                    "translator": "hymt",
                    "include_context": True,
                    "take_ids": [take_id],
                    "force": True,
                },
            )
        self.assertEqual(res.status_code, 200, res.text)
        self.assertIn(take_id, res.json()["tracks"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "translate")
        self.assertEqual(calls[0][1]["target_language"], "Japanese")
        self.assertEqual(calls[0][1]["contexts"][0], "")
        self.assertEqual(calls[0][1]["contexts"][1], "Hello harbor.")

        # 4. Read cues JSON, save inline edits (preserving word timings when text fits), and verify download.
        self.service.save_subtitles(owner, board_id, take_id, [
            {
                "text": "Hello harbor.",
                "start": 0.2,
                "end": 1.4,
                "words": [
                    {"text": "Hello", "start": 0.2, "end": 0.7},
                    {"text": "harbor", "start": 0.75, "end": 1.35},
                ],
            },
        ])
        cues_res = self.client.get(
            f"{API}/boards/{board_id}/takes/{take_id}/subtitles.json",
            params={"translation": "Japanese"},
        )
        self.assertEqual(cues_res.status_code, 200, cues_res.text)
        cues_data = cues_res.json()
        self.assertEqual(cues_data["source"], "aligned")
        self.assertEqual(len(cues_data["cues"][0]["words"]), 2)

        # Minor punctuation edit preserves word alignment and saves manual Japanese translation.
        put_res = self.client.put(
            f"{API}/boards/{board_id}/takes/{take_id}/subtitles",
            json={
                "language": "Japanese",
                "cues": [{
                    "start": 0.2,
                    "end": 1.4,
                    "text": "Hello, harbor!",
                    "translation": "こんにちは、港！",
                }],
            },
        )
        self.assertEqual(put_res.status_code, 200, put_res.text)
        after_edit = self.client.get(
            f"{API}/boards/{board_id}/takes/{take_id}/subtitles.json",
            params={"translation": "Japanese"},
        ).json()
        self.assertEqual(after_edit["source"], "aligned")
        self.assertEqual(after_edit["cues"][0]["text"], "Hello, harbor!")
        self.assertEqual(after_edit["cues"][0]["translation"], "こんにちは、港！")
        self.assertEqual(len(after_edit["cues"][0]["words"]), 2)

        # Board-wide .srt and .vtt downloads respect layout.
        srt_bi = self.client.get(
            f"{API}/boards/{board_id}/subtitles.srt",
            params={"translation": "Japanese", "layout": "bilingual"},
        )
        self.assertEqual(srt_bi.status_code, 200)
        self.assertIn("Hello, harbor!", srt_bi.text)
        self.assertIn("こんにちは、港！", srt_bi.text)

        vtt_tr = self.client.get(
            f"{API}/boards/{board_id}/subtitles.vtt",
            params={"translation": "Japanese", "layout": "translated"},
        )
        self.assertEqual(vtt_tr.status_code, 200)
        self.assertIn("WEBVTT", vtt_tr.text)
        self.assertIn("こんにちは、港！", vtt_tr.text)
        self.assertNotIn("Hello, harbor!", vtt_tr.text)

        ass_full = self.client.get(
            f"{API}/boards/{board_id}/subtitles.ass",
            params={"translation": "Japanese", "layout": "bilingual", "size": 120, "karaoke": "true", "backdrop": "true"},
        )
        self.assertEqual(ass_full.status_code, 200)
        self.assertIn("[Script Info]", ass_full.text)
        self.assertIn("Hello, ", ass_full.text)
        self.assertIn("こんにちは、港！", ass_full.text)

        ass_no_box = self.client.get(
            f"{API}/boards/{board_id}/subtitles.ass", params={"backdrop": "false"},
        )
        self.assertEqual(ass_no_box.status_code, 200)
        self.assertIn(",1,2,1,2,", ass_no_box.text)
        self.assertNotIn(",1,2,1,2,", ass_full.text)

        # Reset reverts take back to prompt-estimated captions.
        del_res = self.client.delete(f"{API}/boards/{board_id}/takes/{take_id}/subtitles")
        self.assertEqual(del_res.status_code, 200, del_res.text)
        self.assertEqual(del_res.json()["scenes"][0]["takes"][0]["subtitle_source"], "prompt")

        # 5. Burn-in ASS options (karaoke=False, backdrop=False) and Hy-MT2 CPU-only guard.
        from h3_app.errors import H3Error
        with self.assertRaises(H3Error):
            sb_subtitles.Translation.from_request({"language": "Japanese", "translator": "hymt"}, gpu_available=False)
        ass_plain = ass_subtitles(
            [Line(None, "Hello", 0.0, 1.0, ("", [("Hello", 0.0, 1.0)]))],
            karaoke=False,
            backdrop=False,
        )
        self.assertNotIn("\\k", ass_plain)
        self.assertIn(",1,2,1,2,", ass_plain)

    def test_board_captions_uses_actual_video_frame_count_matching_render(self):
        from tests.test_storyboard_media import make_video

        created = self.create("Scene one.\n\n---\n\nScene two.")
        board_id = created["id"]
        s0_id, s1_id = created["scenes"][0]["id"], created["scenes"][1]["id"]
        owner = self.store.verify_owner(self.client.cookies[COOKIE])
        # Scene 1 video is 4.5s (108 frames) even though inputs["seconds"] is 5 (or 3).
        clip0 = make_video(self.root / "bc_s0.mp4", width=320, height=192, seconds=4.5, audio=True, rate=24)
        clip1 = make_video(self.root / "bc_s1.mp4", width=320, height=192, seconds=4.0, audio=True, rate=24)
        t0 = self.client.post(
            f"{API}/boards/{board_id}/scenes/{s0_id}/takes",
            files={"file": ("s0.mp4", clip0.read_bytes(), "video/mp4")},
        ).json()["take_id"]
        t1 = self.client.post(
            f"{API}/boards/{board_id}/scenes/{s1_id}/takes",
            files={"file": ("s1.mp4", clip1.read_bytes(), "video/mp4")},
        ).json()["take_id"]

        # Simulate a generated take: strip cached duration/frames and set a shorter inputs.seconds (3s vs actual 4.5s).
        def make_generated_like(doc):
            doc["takes"][t0].pop("duration", None)
            doc["takes"][t0].pop("frames", None)
            doc["takes"][t0].pop("video_meta", None)
            doc["takes"][t0]["inputs"]["seconds"] = 3
            doc["takes"][t1]["prefix_frames"] = 24  # 1.0s overlap trimmed
            doc["takes"][t0]["subtitles"] = [{"text": "First line", "start": 0.5, "end": 1.5, "words": []}]
            doc["takes"][t1]["subtitles"] = [{"text": "Second line", "start": 1.5, "end": 2.5, "words": []}]

        self.service.change(owner, board_id, make_generated_like)
        board = self.service.load(owner, board_id)
        captions = self.service.board_captions(board)
        self.assertEqual(len(captions), 2)
        # Scene 0 is 4.5s (108 frames), Scene 1 trims 1.0s (24 frames), so Scene 1 cue at 1.5s lands at 4.5 + (1.5 - 1.0) = 5.0s!
        self.assertAlmostEqual(captions[1]["start"], 5.0, places=2)
        self.assertAlmostEqual(captions[1]["end"], 6.0, places=2)

    def test_uploaded_media_scene_subtitles_transcribe_translate_and_export(self):
        from h3_app.storyboard.subtitles import Translation
        from tests.test_storyboard_media import make_video

        created = self.create("Second scene.")
        board_id = created["id"]
        url = f"{API}/boards/{board_id}"

        # Add a Media scene and upload a video clip into it.
        added = self.client.post(f"{url}/scenes", json={"kind": "media"}).json()
        media_scene_id = added["scene_id"]
        clip_path = make_video(self.root / "uploaded_scene.mp4", width=320, height=192, seconds=3.5, audio=True, rate=24)
        up = self.client.post(
            f"{url}/scenes/{media_scene_id}/video",
            files={"file": ("uploaded_scene.mp4", clip_path.read_bytes(), "video/mp4")},
        )
        self.assertEqual(up.status_code, 200, up.text)

        # Unprepared Media scene rejects single-scene transcription with a helpful error.
        unprepared = self.client.post(f"{url}/subtitles", json={"scene_id": media_scene_id})
        self.assertEqual(unprepared.status_code, 400)
        self.assertIn("Prepare this video clip first", unprepared.json()["error"])

        # Prepare the uploaded Media scene so it gets its conformed take.
        prep = self.client.post(f"{url}/scenes/{media_scene_id}/prepare")
        self.assertEqual(prep.status_code, 200, prep.text)
        self.assertIsNone(self.wait_for_run(created)["error"])
        board_data = self.client.get(url).json()
        media_scene = next(s for s in board_data["scenes"] if s["id"] == media_scene_id)
        media_take = media_scene["takes"][0]
        self.assertEqual(media_take["subtitle_source"], "none")
        self.assertFalse(media_take["subtitle_analyzed"])

        transcribed_lines = [
            {
                "text": "Welcome aboard.",
                "start": 0.4,
                "end": 1.8,
                "words": [
                    {"text": "Welcome", "start": 0.4, "end": 1.0},
                    {"text": "aboard.", "start": 1.1, "end": 1.8},
                ],
            }
        ]
        # Board-wide /subtitles includes the prepared Media scene.
        with patch("h3_app.storyboard.subtitles.transcribe", return_value=transcribed_lines) as transcribe:
            res = self.client.post(f"{url}/subtitles", json={"force": False})
            self.assertEqual(res.status_code, 200, res.text)
            self.assertIsNone(self.wait_for_run(created)["error"])
            transcribe.assert_called_once()

        board_data = self.client.get(url).json()
        media_scene = next(s for s in board_data["scenes"] if s["id"] == media_scene_id)
        media_take = media_scene["takes"][0]
        self.assertEqual(media_take["subtitle_source"], "aligned")
        self.assertTrue(media_take["subtitle_analyzed"])
        self.assertEqual(media_take["subtitle_count"], 1)
        vtt = self.client.get(media_take["subtitles"])
        self.assertEqual(vtt.status_code, 200)
        self.assertIn("<c>Welcome </c><00:00:01.100><c>aboard.</c>", vtt.text)

        # Single-scene re-transcribe with scene_id + take_id works too.
        updated_lines = [
            {
                "text": "Welcome back.",
                "start": 0.5,
                "end": 1.9,
                "words": [
                    {"text": "Welcome", "start": 0.5, "end": 1.0},
                    {"text": "back.", "start": 1.1, "end": 1.9},
                ],
            }
        ]
        with patch("h3_app.storyboard.subtitles.transcribe", return_value=updated_lines) as transcribe:
            res = self.client.post(
                f"{url}/subtitles",
                json={"force": True, "scene_id": media_scene_id, "take_id": media_take["id"]},
            )
            self.assertEqual(res.status_code, 200, res.text)
            self.assertIsNone(self.wait_for_run(created)["error"])
            transcribe.assert_called_once()

        # Translate the Media scene's transcribed subtitles and verify VTT + full-board SRT export.
        with patch.object(Translation, "translate", return_value=["おかえりなさい。"]):
            tr_res = self.client.post(
                f"{url}/subtitle-translations",
                json={
                    "take_ids": [media_take["id"]],
                    "language": "Japanese",
                    "translator": "gemini",
                    "gemini_api_key": "k",
                },
            )
        self.assertEqual(tr_res.status_code, 200, tr_res.text)
        track_url = tr_res.json()["tracks"][media_take["id"]]
        self.assertIn("Welcome ", self.client.get(track_url).text)
        self.assertIn("<c.translation>おかえりなさい。</c>", self.client.get(track_url).text)

        srt = self.client.get(f"{url}/subtitles.srt", params={"translation": "Japanese", "layout": "bilingual"})
        self.assertEqual(srt.status_code, 200)
        self.assertIn("Welcome back.", srt.text)
        self.assertIn("おかえりなさい。", srt.text)

        # Clear subtitles on the Media scene via DELETE.
        cleared = self.client.delete(f"{url}/takes/{media_take['id']}/subtitles")
        self.assertEqual(cleared.status_code, 200, cleared.text)
        cleared_scene = next(s for s in cleared.json()["scenes"] if s["id"] == media_scene_id)
        self.assertEqual(cleared_scene["takes"][0]["subtitle_source"], "none")
        self.assertFalse(cleared_scene["takes"][0]["subtitle_analyzed"])

    def test_auto_subtitles_transcribes_media_scene_during_generate_remaining(self):
        from tests.test_storyboard_media import make_video

        created = self.create("Generated scene.")
        board_id = created["id"]
        url = f"{API}/boards/{board_id}"
        # Delete the initial generated scene after adding a Media scene so only the Media scene runs.
        added = self.client.post(f"{url}/scenes", json={"kind": "media"}).json()
        media_scene_id = added["scene_id"]
        self.client.delete(f"{url}/scenes/{created['scenes'][0]['id']}")
        clip_path = make_video(self.root / "auto_sub_media.mp4", width=320, height=192, seconds=3.2, audio=True, rate=24)
        self.assertEqual(
            self.client.post(
                f"{url}/scenes/{media_scene_id}/video",
                files={"file": ("auto_sub_media.mp4", clip_path.read_bytes(), "video/mp4")},
            ).status_code,
            200,
        )
        self.assertEqual(self.client.put(f"{url}/subtitle-settings", json={"auto_subtitles": True}).status_code, 200)

        lines = [{"text": "Auto media line.", "start": 0.2, "end": 1.4, "words": []}]
        with patch("h3_app.storyboard.subtitles.transcribe", return_value=lines) as transcribe, \
             patch("h3_app.dubbing.tools.stop"):
            res = self.client.post(f"{url}/generate", json={"action": "remaining"})
            self.assertEqual(res.status_code, 200, res.text)
            self.assertIsNone(self.wait_for_run(created)["error"])
            transcribe.assert_called_once()

        board_data = self.client.get(url).json()
        take = board_data["scenes"][0]["takes"][0]
        self.assertTrue(take["subtitle_analyzed"])
        self.assertEqual(take["subtitle_count"], 1)

    def test_subtitle_translation_bisects_on_count_mismatch_and_hymt_handles_none_report(self):
        from h3_app.storyboard import subtitles as sb_subtitles

        # 1. LLM count-mismatch ("Expected 4 translations, got 2.") bisects recursively and succeeds.
        seen_batches = []

        def fake_once(self_tr, texts, **kwargs):
            seen_batches.append(list(texts))
            if len(texts) > 2:
                raise ValueError(f"Expected {len(texts)} translations, got {len(texts) - 1}.")
            return [f"ZH:{t}" for t in texts]

        tr = sb_subtitles.Translation(language="Chinese", translator=sb_subtitles.TRANSLATOR_GEMINI, api_key="k")
        with patch.object(sb_subtitles.Translation, "_translate_llm_once", fake_once):
            out = tr.translate(["Line 1", "Line 2", "Line 3", "Line 4"])
        self.assertEqual(out, ["ZH:Line 1", "ZH:Line 2", "ZH:Line 3", "ZH:Line 4"])
        self.assertEqual(seen_batches, [
            ["Line 1", "Line 2", "Line 3", "Line 4"],
            ["Line 1", "Line 2"],
            ["Line 3", "Line 4"],
        ])

        # 2. Hy-MT2 translation via /subtitle-translations passes a callable report (never None) to dubbing.tools.run.
        created = self.create("Hello.")
        board_id = created["id"]
        url = f"{API}/boards/{board_id}"
        self.assertEqual(
            self.client.post(f"{url}/generate", json={"action": "scene", "scene_id": created["scenes"][0]["id"]}).status_code,
            200,
        )
        self.assertIsNone(self.wait_for_run(created)["error"])
        owner = self.store.verify_owner(self.client.cookies[COOKIE])
        take_id = self.client.get(url).json()["scenes"][0]["takes"][0]["id"]
        self.service.save_subtitles(owner, board_id, take_id, [{"text": "Hello", "start": 0.1, "end": 1.0, "words": []}])

        captured_reports = []

        def fake_tools_run(op, payload, runtime, **kwargs):
            captured_reports.append(kwargs.get("report"))
            kwargs["report"]("Testing progress callback")
            return {"texts": ["你好"]}

        with patch("h3_app.dubbing.tools.run", side_effect=fake_tools_run):
            res = self.client.post(
                f"{url}/subtitle-translations",
                json={"take_ids": [take_id], "language": "Chinese", "translator": "hymt"},
            )
        self.assertEqual(res.status_code, 200, res.text)
        self.assertTrue(callable(captured_reports[0]))

    def test_match_video_resolution_updates_storyboard_canvas_and_marks_stale(self):
        from tests.test_storyboard_media import make_video

        created = self.create("Generated scene.")
        board_id = created["id"]
        gen_scene_id = created["scenes"][0]["id"]
        url = f"{API}/boards/{board_id}"

        # Generate the first scene so we can verify resolution change still works and marks it out of date.
        self.assertEqual(
            self.client.post(f"{url}/generate", json={"action": "scene", "scene_id": gen_scene_id}).status_code,
            200,
        )
        self.assertIsNone(self.wait_for_run(created)["error"])

        # Add a Media scene; before uploading a video, match-resolution refuses cleanly.
        media_scene_id = self.client.post(f"{url}/scenes", json={"kind": "media"}).json()["scene_id"]
        no_vid = self.client.post(f"{url}/scenes/{media_scene_id}/match-resolution")
        self.assertEqual(no_vid.status_code, 400)
        self.assertIn("Choose a video first", no_vid.json()["error"])

        # Non-media scene refuses cleanly.
        non_media = self.client.post(f"{url}/scenes/{gen_scene_id}/match-resolution")
        self.assertEqual(non_media.status_code, 400)

        # Upload a 1280x720 video -> nearest 32px grid is 1280x704 (round(22.5) * 32).
        clip_path = make_video(self.root / "hd_clip.mp4", width=1280, height=720, seconds=3.2, audio=True, rate=24)
        up = self.client.post(
            f"{url}/scenes/{media_scene_id}/video",
            files={"file": ("hd_clip.mp4", clip_path.read_bytes(), "video/mp4")},
        )
        self.assertEqual(up.status_code, 200, up.text)
        media_payload = next(s for s in up.json()["scenes"] if s["id"] == media_scene_id)
        self.assertEqual(media_payload["video"]["grid_size"], [1280, 704])

        matched = self.client.post(f"{url}/scenes/{media_scene_id}/match-resolution")
        self.assertEqual(matched.status_code, 200, matched.text)
        data = matched.json()
        self.assertIn("1280×704", data["settings"])
        media_after = next(s for s in data["scenes"] if s["id"] == media_scene_id)
        self.assertEqual(media_after["video"]["canvas"], [1280, 704])
        gen_after = next(s for s in data["scenes"] if s["id"] == gen_scene_id)
        self.assertEqual(gen_after["state"], "outdated")

        # Prepare the Media scene, save subtitles + translation, change Fit, and re-prepare:
        # subtitles & translations stay preserved when video + In/Out didn't change.
        self.assertEqual(self.client.post(f"{url}/scenes/{media_scene_id}/prepare").status_code, 200)
        self.assertIsNone(self.wait_for_run(created)["error"])
        owner = self.store.verify_owner(self.client.cookies[COOKIE])
        first_take_id = next(s for s in self.client.get(url).json()["scenes"] if s["id"] == media_scene_id)["in_use"]
        self.service.save_subtitles(owner, board_id, first_take_id, [{"text": "Keep me", "start": 0.2, "end": 1.2, "words": []}])
        self.service.edit_take_subtitles(
            owner, board_id, first_take_id,
            [{"text": "Keep me", "start": 0.2, "end": 1.2, "translation": "保留我"}],
            language="Chinese",
        )
        self.assertEqual(self.client.patch(f"{url}/scenes/{media_scene_id}", json={"fit": "crop"}).status_code, 200)
        self.assertEqual(self.client.post(f"{url}/scenes/{media_scene_id}/prepare").status_code, 200)
        self.assertIsNone(self.wait_for_run(created)["error"])
        reprepared = next(s for s in self.client.get(url).json()["scenes"] if s["id"] == media_scene_id)
        self.assertNotEqual(reprepared["in_use"], first_take_id)
        self.assertEqual(reprepared["takes"][0]["subtitle_count"], 1)
        self.assertIn("Chinese", reprepared["takes"][0]["subtitle_translations"])
        # Because no continuing scene follows this Media scene, prepare skips cutting _tail.mp4.
        stored_take = self.service.load(owner, board_id)["takes"][reprepared["in_use"]]
        self.assertIsNone(stored_take.get("tail"))

    def test_set_resolution_updates_canvas_snaps_to_grid_and_marks_stale(self):
        created = self.create("Generated scene.")
        board_id = created["id"]
        gen_scene_id = created["scenes"][0]["id"]
        url = f"{API}/boards/{board_id}"

        # Boot exposes resolution presets.
        boot = self.client.get(f"{API}/boot").json()
        self.assertTrue(any(p["width"] == 1920 and p["height"] == 1088 for p in boot.get("resolutions", [])))

        # Invalid or out-of-range dimensions fail cleanly.
        self.assertEqual(self.client.put(f"{url}/resolution", json={"width": 100, "height": 768}).status_code, 400)
        self.assertEqual(self.client.put(f"{url}/resolution", json={"width": "bad", "height": 768}).status_code, 400)

        # Generate the scene so we can verify changing resolution marks it out of date.
        self.assertEqual(
            self.client.post(f"{url}/generate", json={"action": "scene", "scene_id": gen_scene_id}).status_code,
            200,
        )
        self.assertIsNone(self.wait_for_run(created)["error"])

        # Setting a non-multiple-of-32 resolution snaps to the 32px grid (1280x720 -> 1280x704).
        updated = self.client.put(f"{url}/resolution", json={"width": 1280, "height": 720})
        self.assertEqual(updated.status_code, 200, updated.text)
        data = updated.json()
        self.assertEqual(data["canvas"], [1280, 704])
        self.assertIn("1280×704", data["settings"])
        gen_after = next(s for s in data["scenes"] if s["id"] == gen_scene_id)
        self.assertEqual(gen_after["state"], "outdated")

    def test_send_scene_to_avatar_resolves_cast_portrait_and_audio_refs(self):
        created = self.create("Mei speaks softly.")
        board_id = created["id"]
        scene_id = created["scenes"][0]["id"]
        url = f"{API}/boards/{board_id}"

        # Add a cast member + reference audio + switch mode in one atomic scene PATCH.
        cast_res = self.client.post(
            f"{url}/cast",
            data={"name": "Mei"},
            files={"file": ("mei.png", b"png-portrait", "image/png")},
        )
        self.assertEqual(cast_res.status_code, 200, cast_res.text)
        edit_res = self.client.patch(
            f"{url}/scenes/{scene_id}",
            json={"title": "Intro Beat", "mode": sb.REFERENCES, "cast": ["Mei"]},
        )
        self.assertEqual(edit_res.status_code, 200, edit_res.text)
        self.assertEqual(edit_res.json()["scenes"][0]["title"], "Intro Beat")
        self.assertEqual(edit_res.json()["scenes"][0]["mode"], sb.REFERENCES)

        audio_res = self.client.post(
            f"{url}/scenes/{scene_id}/media/ref_audios",
            files=[("files", ("voice.wav", b"RIFFfakewav", "audio/wav"))],
        )
        self.assertEqual(audio_res.status_code, 200, audio_res.text)

        captured = {}

        def fake_handoff(owner, **kwargs):
            captured["owner"] = owner
            captured.update(kwargs)

        with patch("h3_app.vidu_s3.receive_handoff", side_effect=fake_handoff):
            res = self.client.post(f"{url}/scenes/{scene_id}/send-to-avatar")
        self.assertEqual(res.status_code, 200, res.text)
        self.assertTrue(captured["portrait"] and Path(captured["portrait"]).is_file())
        self.assertTrue(captured["audio"] and Path(captured["audio"]).is_file())
        self.assertEqual(captured["direction_brief"], "Mei speaks softly.")
        self.assertEqual(captured["return_storyboard"], {"storyboard_id": board_id, "scene_id": scene_id})
