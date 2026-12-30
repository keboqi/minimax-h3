"""The Soundstage page's illustrated video: settings, planning, pasted plans, drawing, its stills and saving.

The planner runs for real with its writer replaced; drawing is replaced by a fake that keeps two
stills, and saving to Media renders with FFmpeg replaced.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
import gradio as gr

from h3_app.soundstage.results import SOUNDSTAGE_FAMILY
from h3_app.jobs import JOBS
from h3_app.provenance import write_snapshot
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.soundstage.bindings import SoundstageActions
from h3_ui.soundstage.handlers import SoundstageHandlers, SoundstageServices
from h3_ui.soundstage.page import install_soundstage_page
from h3_app.soundstage.visuals import Shot
from h3_ui.soundstage import visuals
from h3_ui.soundstage.visuals import DEFAULT_STYLE, STYLE_PRESETS, VideoExport

API = "/soundstage/api"
NAME = {"name": "Night Market"}
PLAN = {"style": "ink wash", "continuity": {"Mia": "yellow raincoat"},
        "shots": [{"start": 0, "transition": "cut", "beat": "The stall", "references": ["Mia"],
                   "prompt": "Mia at her plum stall in the rain."},
                  {"start": 4, "transition": "dissolve", "beat": "The radio", "references": [],
                   "prompt": "An old radio glowing on a shelf."}]}


class SoundstagePageVideoTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        drama3 = self.root / "outputs" / "h3" / "drama3"
        drama3.mkdir(parents=True)
        self.runtime = SimpleNamespace(outputs_dir=self.root / "outputs", output_dir=self.root / "outputs" / "h3",
                                       input_dir=self.root / "input",
                                       prompt_systems={"Sound Stage visuals": Path("prompts/prompt_soundstage_visuals.txt")})
        self.mix = drama3 / f"night_20261108-120000_{uuid.uuid4().hex}.mp3"
        self.mix.write_bytes(b"ID3")
        write_snapshot(self.mix, {"family": SOUNDSTAGE_FAMILY, "settings": {
            "duration": 8.0, "chunks": [{"name": "Mia", "text": "Plums!", "take": "a" * 32, "start": 0, "end": 2,
                                         "lines": [{"text": "Plums!", "start": 0, "end": 2}]}], "sounds": []}})
        self.renders = []
        deps = SimpleNamespace(resolve_result=lambda name: drama3 / Path(name).name, runtime_config=lambda: self.runtime)
        controller = SimpleNamespace(fields={"qwen__steps": SimpleNamespace(value=8), "qwen__seed": SimpleNamespace(value=-1)})
        self.export = VideoExport(controller, deps, self.fake_export, [("Qwen Image", "qwen"), ("FLUX 3", "flux3")])
        handlers = SoundstageHandlers(SoundstageServices(runtime_config=lambda: self.runtime, stage_file=lambda *args: "",
                                                 generation_services=lambda: None, free_gpu=lambda: None))
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_soundstage_page(app, SoundstageActions.of(handlers, interrupt=lambda *args, **kwargs: ""), store=self.store,
                                output_dir=self.root / "outputs", takes_dir=lambda: self.root / "takes",
                                runtime_config=lambda: self.runtime, video_export=self.export)
        self.client = TestClient(app)
        self.client.get(f"{API}/boot")
        # An 8-second mix holds at most four shots; the sample plan has two.
        self.store.save_soundstage_project("Night Market", {"text": "Mia: Plums!", "shown_slots": 1, "video_limit": 2})
        self.store.mark_soundstage_generated("Night Market", str(self.mix))

    def test_checkpoint_restores_separate_copy_without_overwriting_later_edits(self):
        url = f"{API}/project/checkpoints"
        point = self.ok(self.client.post(url, params=NAME, json={"label": "Before edits"}))
        items = self.ok(self.client.get(url, params=NAME))["items"]
        self.assertEqual(items[0]["id"], point["id"])
        self.assertEqual(items[0]["label"], "Before edits")
        with self.store.edit_soundstage_project(NAME["name"]) as data:
            data["text"] = "Mia: Later!"
        # The fixture MP3 is a stub and has no waveform to index.
        with patch("h3_app.media_catalog.MediaCatalog.prepare", return_value=None):
            restored = self.ok(self.client.post(url, params=NAME, json={"restore": point["id"]}))
        self.assertNotEqual(restored["name"], NAME["name"])
        self.assertEqual(self.store.soundstage_project(restored["name"])[0]["text"], "Mia: Plums!")
        self.assertEqual(self.store.soundstage_project(NAME["name"])[0]["text"], "Mia: Later!")

    def fake_export(self, result_name, engine, style, limit, use_references, orientation, only, *values):
        """Draw two images (the second dissolving in at 4 s) and keep them as the mix's stills."""
        from PIL import Image

        self.renders.append((result_name, engine, style, limit, use_references, values))
        self.drawn_orientation = orientation
        self.drawn_only = json.loads(only)
        yield gr.skip(), "Shot 1 of 2"
        images = []
        for index, color in enumerate(("red", "blue")):
            image = self.root / f"drawn-{len(self.renders)}-{index}.png"
            Image.new("RGB", (64, 36), color).save(image)
            images.append(image)
        shots = [Shot(0, 96, False, "Mia at her stall.", "The stall"), Shot(96, 96, True, "The radio.", "The radio")]
        record = visuals.keep_stills(self.mix, self.runtime.output_dir, shots, images, {"model": engine})
        yield str(record), "Drew 2 images."

    def ok(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertNotIn("error", data)
        return data

    def project(self):
        return self.ok(self.client.get(f"{API}/project", params=NAME))

    def wait(self):
        for _ in range(300):
            run = self.project()["video_run"]
            if run and not run["active"]:
                return run
            time.sleep(0.02)
        self.fail("The video run did not finish.")

    def test_regeneration_protection_and_stale_selection(self):
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        ids = [row["shot_id"] for row in self.project()["video"]["plan"]["rows"]]
        self.ok(self.client.post(f"{API}/project/video/protect", params=NAME, json={"ids": ids[:1], "locked": True}))
        self.assertEqual(self.project()["video"]["protected_shots"], ids[:1])
        url = f"{API}/project/video/draw"
        self.assertEqual(self.client.post(url, params=NAME, json={"only": [0]}).status_code, 400)
        self.assertEqual(self.client.post(url, params=NAME, json={"only": [1], "shot_ids": ids[:1]}).status_code, 400)
        self.ok(self.client.post(url, params=NAME, json={"only": "all"}))
        self.wait()
        self.assertEqual(self.drawn_only, [1])

    def test_stock_binding_keeps_prompt_and_checks_catalog_and_neighbors(self):
        from h3_app.soundstage import stock
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        ids = [row["shot_id"] for row in self.project()["video"]["plan"]["rows"]]
        folder = self.root / "catalog"
        folder.mkdir()
        (folder / "rain.mp4").write_bytes(b"test video")
        with patch.object(stock, "load_catalog", return_value={"clips": [{"filename": "rain.mp4"}]}), \
             patch.object(stock, "STOCK_DIR", folder), patch.object(stock, "clip_file_path", return_value=folder / "rain.mp4"):
            url = f"{API}/project/video/stock"
            data = {"shot_id": ids[0], "description": "Rain at the market", "filename": "rain.mp4", "preset": "inset"}
            self.assertEqual(self.client.post(url, params=NAME, json={**data, "filename": "../other.mp4"}).status_code, 400)
            self.assertEqual(self.client.post(url, params=NAME, json={**data, "description": " "}).status_code, 400)
            row = self.ok(self.client.post(url, params=NAME, json=data))["video"]["plan"]["rows"][0]
            self.assertEqual(row["video"]["description"], data["description"])
            self.assertEqual(row["video"]["rect"]["preset"], "inset")
            self.assertTrue(row["video"]["window"]["muted"])
            self.assertEqual(self.client.get(row["video_url"]).content, b"test video")
            self.assertEqual(self.client.post(url, params=NAME, json={**data, "shot_id": ids[1]}).status_code, 400)

    def test_generated_video_edits_keep_the_clip_and_detect_prompt_reversion(self):
        from h3_app.soundstage.visual_plan import edit_shot
        plan = edit_shot(PLAN, 0, video={"media_file": "clip.mp4", "source": "generate", "description": "Rain"})
        edited = edit_shot(plan, 0, video={"description": "Storm"})
        self.assertEqual(edited["shots"][0]["video_inputs"], ["Rain", True])
        self.assertEqual(edited["shots"][0]["video"]["media_file"], "clip.mp4")
        reverted = edit_shot(edited, 0, video={"description": "Rain"})
        self.assertEqual(reverted["shots"][0]["video_inputs"][0], reverted["shots"][0]["video"]["description"])

    def test_boot_and_defaults(self):
        boot = self.ok(self.client.get(f"{API}/boot"))["video"]
        self.assertEqual([engine["id"] for engine in boot["engines"]], ["qwen", "flux3"])
        self.assertEqual(boot["default_style"], DEFAULT_STYLE)
        video = self.project()["video"]
        self.assertEqual((video["engine"], video["preset"], video["limit"], video["continuity"]),
                         ("qwen", DEFAULT_STYLE, 2, True))
        self.assertEqual(video["plan"], {"rows": [], "subjects": [], "art_style": "", "counts": {}, "stale": False, "saved": False, "saved_settings": None})
        self.assertIsNone(video["latest"])

    def test_effect_enhancement_uses_the_same_text_contract_for_writer_and_paste(self):
        from PIL import Image
        from h3_ui.soundstage import effect_regions

        self.runtime.script_dir = Path.cwd()
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        list(self.fake_export(self.mix.name, "qwen", "ink wash", 2, True, "landscape", '"all"'))
        folder = visuals.stills_dir(self.mix, self.runtime.output_dir)

        def call(action, body=None):
            return self.client.post(f"{API}/project/video/effects/{action}", params=NAME, json=body or {})

        def segment(path, labels, _services, _runtime):
            manifest = effect_regions.manifest_path(folder, path.name, labels)
            manifest.parent.mkdir(exist_ok=True)
            mask = f"{path.name}.{'a' * 32}.region_1.png"
            Image.new("RGBA", (64, 36), (255, 255, 255, 200)).save(manifest.parent / mask)
            manifest.write_text(json.dumps([{"id": "region_1", "label": "window", "mask": mask,
                                             "box": [0, 0, 0.5, 1]}]), encoding="utf-8")

        self.export.deps.generation_services = lambda: None
        with patch.object(effect_regions, "prepare"), patch.object(effect_regions, "segment", side_effect=segment) as sam:
            self.ok(call("segment"))
            self.assertIsNone(self.wait()["error"])
            self.assertEqual(sam.call_count, 2)
            self.ok(call("segment"))
            self.assertEqual(sam.call_count, 2)

        copied = self.ok(call("prompt"))["prompt"]
        request = json.loads(copied.split("\n\n")[-1])
        first, second = request["shots"]
        self.assertEqual(first["regions"][0]["position"], "middle left")
        # Text-only copy adds the image prompt to the shared shot context.
        self.assertIn("shot_prompt", first)
        self.assertIn("shot_prompt", second)
        for field in ("beat", "duration_s", "sounds", "effects", "normal_map"):
            self.assertIn(field, first)
        for omitted in ("speech", "depth_summary"):
            self.assertNotIn(omitted, first)
        stack = [{"preset": "rain", "mode": "inside", "region_id": "region_1"},
                 {"preset": "cold_tint", "mode": "inside", "region_id": "region_1"}]
        reply = json.dumps({"revision": request["revision"], "shots": [
            {"shot_id": first["shot_id"], "action": "replace", "effects": stack},
            {"shot_id": second["shot_id"], "action": "keep"},
        ]})
        pasted = self.ok(call("reply", {"reply": reply}))["video"]["effect_enhancement"]["proposal"]
        self.assertEqual(pasted["decisions"][0]["effects"], stack)
        with patch("h3_app.soundstage.effect_enhancement.write_prompt", return_value=(reply, "OK")) as writer:
            self.ok(call("generate", {"writer": {"openai_model": "selected-model",
                                                   "prompt_writer_backend": "OpenAI-compatible"}}))
            self.assertIsNone(self.wait()["error"])
            media_labels = [label for label, _ in writer.call_args.kwargs["media_values"]]
            self.assertIn(f"<Shot Image: {first['shot_id']}>", media_labels)
            self.assertIn(f"<Shot Image: {second['shot_id']}>", media_labels)
            self.assertTrue(any(label.startswith(f"<Segmented Regions Overlay: {first['shot_id']}>") for label in media_labels))
            self.assertEqual(writer.call_args.kwargs["openai_model"], "selected-model")
            gen_req = json.loads(writer.call_args.kwargs["request_text"])
            self.assertEqual(gen_req["revision"], request["revision"])
            self.assertNotIn("shot_prompt", gen_req["shots"][0])
        generated = self.project()["video"]["effect_enhancement"]["proposal"]
        self.assertEqual(pasted["decisions"], generated["decisions"])
        with patch("h3_ui.soundstage.effect_routes.WRITER_BATCH_SIZE", 1), patch(
            "h3_app.soundstage.effect_enhancement.write_prompt", return_value=(reply, "OK")
        ) as writer:
            self.ok(call("generate"))
            self.assertIsNone(self.wait()["error"])
            self.assertEqual(writer.call_count, 2)
            next_request = json.loads(writer.call_args.kwargs["request_text"])
            self.assertEqual(next_request["shots"][0]["previous_shot"]["effects"], stack)
        generated = self.project()["video"]["effect_enhancement"]["proposal"]
        self.assertEqual(pasted["decisions"], generated["decisions"])
        with self.store.edit_soundstage_project(NAME["name"]) as project:
            project["text"] = "Mia: Plums?"
        updated = json.loads(self.ok(call("prompt"))["prompt"].split("\n\n")[-1])
        self.assertNotEqual(updated["revision"], request["revision"])
        self.assertIsNone(self.project()["video"]["effect_enhancement"]["proposal"])
        self.assertEqual(call("apply", {"id": generated["id"]}).status_code, 400)
        with self.store.edit_soundstage_project(NAME["name"]) as project:
            project["text"] = "Mia: Plums!"
        changed = self.ok(call("apply", {"id": generated["id"]}))["video"]
        self.assertEqual(changed["stills"]["shots"][0]["effects"], ["rain", "cold_tint"])
        self.assertNotIn("effect_layers", changed["stills"]["shots"][1])
        self.assertEqual(self.client.get(changed["stills"]["shots"][0]["effect_layers"][0]["mask_url"]).status_code, 200)
        self.assertEqual(call("reply", {"reply": reply}).status_code, 400)
        shot = changed["effect_enhancement"]["shots"][0]
        manually = self.ok(call("shot", {"shot_id": shot["shot_id"], "image": shot["image"], "effects": []}))
        self.assertEqual(manually["video"]["stills"]["shots"][0]["effect_layers"], [])
        request = json.loads(self.ok(call("prompt"))["prompt"].split("\n\n")[-1])
        self.assertEqual([item["shot_id"] for item in request["shots"]], [second["shot_id"]])
        list(self.fake_export(self.mix.name, "qwen", "ink wash", 2, True, "landscape", '"all"'))
        self.assertNotIn("effect_layers", self.project()["video"]["stills"]["shots"][0])

    def test_workshop_draws_gpt_images_before_speech_and_carries_them_to_the_mix(self):
        from PIL import Image
        from h3_ui.soundstage.project_visuals import carry_project_stills
        from h3_ui.soundstage.visuals import video_export

        drawn = []
        def generate(engine, mode, prompt, refs, captured):
            from h3_app.jobs import CURRENT_JOB
            self.assertFalse(CURRENT_JOB.get().has_gpu)
            path = self.runtime.output_dir / f"api-{uuid.uuid4().hex}.png"
            Image.new("RGB", (8, 8)).save(path)
            drawn.append(path)
            yield [str(path)], "Complete"

        controller = SimpleNamespace(fields={}, generate=generate)
        export = video_export(controller, self.export.deps)
        export.engines = [("GPT Image", "gpt_image")]
        handlers = SoundstageHandlers(SoundstageServices(runtime_config=lambda: self.runtime, stage_file=None,
                                                 generation_services=None, free_gpu=None))
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_soundstage_page(app, SoundstageActions.of(handlers, interrupt=None), store=self.store,
                                output_dir=self.root / "outputs", takes_dir=lambda: self.root / "takes",
                                runtime_config=lambda: self.runtime, video_export=export, gpu=False)
        self.client = TestClient(app)
        self.client.get(f"{API}/boot")
        self.store.mark_soundstage_generated("Night Market", "")
        plan = {"shots": [dict(cue=0, offset=offset, transition="cut", beat="Plums", prompt="A plum stall.")
                          for offset in (0, 0.5)]}
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(plan)}))
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME, json={"only": [0]}))
        self.assertIsNone(self.wait()["error"])
        before = self.project()["video"]
        self.assertEqual(len(drawn), 1)
        self.assertEqual(before["plan"]["counts"]["drawn"], 1)
        for row in before["plan"]["rows"]:
            if row["image"]:
                self.assertEqual(self.client.get(row["image"]).status_code, 200)
        self.store.mark_soundstage_generated("Night Market", str(self.mix))
        carry_project_stills(self.store, "Night Market", None, str(self.mix), export)
        after = self.project()["video"]
        self.assertEqual(after["plan"]["counts"]["drawn"], 1)
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME, json={"only": "missing"}))
        self.assertIsNone(self.wait()["error"])
        self.assertEqual(self.project()["video"]["plan"]["counts"]["drawn"], 2)
        self.assertEqual(len(drawn), 2)

    def test_style_previews_are_drawn_with_the_projects_model_and_served(self):
        from PIL import Image

        boot = self.ok(self.client.get(f"{API}/boot"))["video"]
        self.assertEqual([name for group in boot["style_groups"] for name in group["presets"]], list(boot["styles"]))
        self.assertEqual(set(boot["style_uses"]), set(boot["styles"]))
        drawn = []

        def fake_preview(engine, presets, *values):
            drawn.append((engine, json.loads(presets), values))
            image = self.root / "preview.png"
            Image.new("RGB", (64, 36), "green").save(image)
            file = visuals.keep_preview(self.runtime.output_dir, engine, "Anime", image)
            yield file, "Drew 1 style preview."

        self.export.preview = fake_preview
        self.assertEqual(self.project()["video"]["previews"], {})
        run = self.ok(self.client.post(f"{API}/project/video/preview", params=NAME, json={"presets": ["Anime"]}))["video_run"]
        self.assertEqual(run["kind"], "preview")
        self.assertIsNone(self.wait()["error"])
        self.assertEqual(drawn, [("qwen", ["Anime"], (8, -1))])
        previews = self.project()["video"]["previews"]
        self.assertEqual(list(previews), ["Anime"])
        response = self.client.get(previews["Anime"])
        self.assertEqual((response.status_code, response.headers["content-type"]), (200, "image/jpeg"))
        self.assertEqual(self.client.get(f"{API}/video/preview", params={"engine": "qwen", "file": "x.jpg"}).status_code, 404)
        # Another model has its own previews.
        self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_engine": "flux3"}))
        self.assertEqual(self.project()["video"]["previews"], {})
        refused = self.client.post(f"{API}/project/video/preview", params=NAME, json={"presets": ["Nope"]})
        self.assertIn("Pick style presets", refused.text)

    def test_bundled_style_previews_are_served_on_fresh_deployments(self):
        self.export.engines.extend([("GPT Image", "gpt_image"), ("Nano Banana", "nano_banana"), ("MAI-Image", "mai_image")])
        # When GPT Image is available, projects without a saved engine default to it.
        self.assertEqual(self.project()["video"]["engine"], "gpt_image")
        for engine in ("gpt_image", "nano_banana", "mai_image"):
            self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_engine": engine}))
            previews = self.project()["video"]["previews"]
            self.assertEqual(set(previews), set(STYLE_PRESETS))
        response = self.client.get(previews["Digital painting"])
        self.assertEqual((response.status_code, response.headers["content-type"]), (200, "image/jpeg"))
        self.assertGreater(len(response.content), 1000)

    def test_settings_are_saved_and_kept_in_range(self):
        video = self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={
            "video_style": "Oil paint, thick impasto", "video_limit": 500, "video_engine": "flux3",
            "video_continuity": False}))["video"]
        self.assertEqual((video["style"], video["preset"], video["limit"], video["engine"], video["continuity"]),
                         ("Oil paint, thick impasto", "Custom", 64, "flux3", False))
        self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_continuity": True}))
        self.assertTrue(self.project()["video"]["continuity"])

    def test_subtitles_are_shown_by_default_and_their_size_is_kept_in_range(self):
        boot_video = self.ok(self.client.get(f"{API}/boot"))["video"]
        self.assertEqual(boot_video["subtitle_sizes"], [50, 200, 10])
        self.assertEqual(
            (boot_video["default_subtitle_style"], boot_video["default_avatar_size"], boot_video["default_dialogue_opacity"]),
            ("cinema", 50, 30),
        )
        video = self.project()["video"]
        self.assertEqual(
            (video["subtitles"], video["subtitle_size"], video["subtitle_style"], video["avatar_size"], video["dialogue_opacity"]),
            (True, 100, "cinema", 50, 30),
        )
        video = self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={
            "video_subtitles": False, "video_subtitle_size": 130}))["video"]
        self.assertEqual((video["subtitles"], video["subtitle_size"]), (False, 130))
        for asked, kept in ((10, 50), (900, 200)):
            video = self.ok(self.client.patch(f"{API}/project/video", params=NAME,
                                              json={"video_subtitle_size": asked}))["video"]
            self.assertEqual(video["subtitle_size"], kept)

    def test_planning_saves_a_plan_for_these_settings(self):
        with patch("h3_app.soundstage.visual_plan.write_prompt", return_value=(json.dumps(PLAN), "ok")) as writer:
            run = self.ok(self.client.post(f"{API}/project/video/plan", params=NAME,
                                           json={"writer": {"gemini_api_key": "k"}}))["video_run"]
            self.assertEqual(run["kind"], "plan")
            run = self.wait()
        self.assertIsNone(run["error"])
        self.assertTrue(run["status"].startswith("Planned 2 shots"))
        writer.assert_called_once()
        rows = self.project()["video"]["plan"]["rows"]
        self.assertEqual([(row["beat"], row["transition"]) for row in rows], [("The stall", "Cut"), ("The radio", "Dissolve")])
        self.assertTrue(rows[0]["prompt"])
        # Another style and frame use the same plan: only the drawing prompt changes.
        video = self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={
            "video_style": STYLE_PRESETS["Pixel art"], "video_orientation": "portrait"}))["video"]
        self.assertEqual((video["preset"], video["orientation"]), ("Pixel art", "portrait"))
        self.assertEqual([(row["beat"], row["prompt"]) for row in video["plan"]["rows"]],
                         [(row["beat"], row["prompt"]) for row in rows])
        self.assertFalse(video["plan"]["stale"])
        refused = self.client.patch(f"{API}/project/video", params=NAME, json={"video_orientation": "square"})
        self.assertIn("Unknown video_orientation", refused.text)
        # Another Minimum shots has no plan yet: the table empties and names the saved plan's.
        plan = self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_limit": 3}))["video"]["plan"]
        self.assertEqual((plan["rows"], plan["stale"], plan["saved_settings"]), ([], True, {"limit": 2}))
        plan = self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_limit": 2}))["video"]["plan"]
        self.assertEqual((len(plan["rows"]), plan["stale"], plan["saved_settings"]), (2, False, None))

    def test_drawing_waits_for_planning_on_the_same_mix(self):
        """Drawing uses the plan and saving the stills, so a mix runs one of them at a time."""
        from threading import Event

        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        release = Event()

        def slow_writer(*args, **kwargs):
            release.wait(10)
            return json.dumps(PLAN), "ok"

        with patch("h3_app.soundstage.visual_plan.write_prompt", side_effect=slow_writer):
            self.ok(self.client.post(f"{API}/project/video/plan", params=NAME, json={}))
            batch = self.ok(self.client.get(f"{API}/batch"))
            self.assertTrue(next(row for row in batch["projects"] if row["name"] == NAME["name"])["busy"])
            refused = self.client.post(f"{API}/project/video/draw", params=NAME)
            self.assertIn("already being planned", refused.json()["error"])
            refused = self.client.post(f"{API}/project/video/plan", params=NAME, json={})
            self.assertIn("already being planned", refused.json()["error"])
            release.set()
            self.assertIsNone(self.wait()["error"])  # A refused request cannot invalidate the active planner.

    def test_a_pasted_plan_is_checked_then_saved(self):
        refused = self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": "not json"})
        self.assertIn("error", refused.json())
        data = self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        self.assertEqual(data["message"], "Applied the pasted 2-shot plan.")
        self.assertEqual(len(data["video"]["plan"]["rows"]), 2)
        prompt = self.ok(self.client.post(f"{API}/project/video/prompt", params=NAME))["prompt"]
        self.assertIn("Plums!", prompt)

    def draw(self):
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME))
        return self.wait()

    def test_static_site_export_contains_the_playable_mix_without_editor_data(self):
        from io import BytesIO
        from zipfile import ZipFile

        url = f"{API}/project/video/site"
        self.assertEqual(self.client.post(url, params=NAME).status_code, 400)
        self.draw()
        response = self.client.post(url, params=NAME)
        self.assertEqual(response.status_code, 200, response.content[:200])
        self.assertEqual(response.headers["content-type"], "application/zip")
        with ZipFile(BytesIO(response.content)) as archive:
            names = set(archive.namelist())
            self.assertIn("index.html", names)
            self.assertIn(".nojekyll", names)
            self.assertIn("fullscreen.js", names)
            self.assertIn("stage_interact.js", names)
            scene = json.loads(archive.read("scene.json"))
            self.assertEqual(archive.read(scene["audio"]), b"ID3")
            self.assertEqual(len(scene["shots"]), 2)
            self.assertGreater(scene["duration"], 0)
            self.assertTrue(scene["speakers"])
            for shot in scene["shots"]:
                self.assertTrue(archive.read(shot["url"]).startswith(b"\xff\xd8"))
            self.assertEqual(scene["dialogue"]["lines"][0]["text"], "Plums!")
            self.assertNotIn("take", scene["dialogue"]["lines"][0])
            self.assertNotIn("/soundstage/api", json.dumps(scene))
            self.assertNotIn(str(self.root), json.dumps(scene))

    def test_cloudflare_refuses_missing_credentials_and_redacts_provider_errors(self):
        import os

        endpoint = f"{API}/project/video/publish"
        with patch.dict(os.environ, CLOUDFLARE_API_TOKEN=""):
            response = self.client.post(endpoint, params=NAME, json={"public": True})
            self.assertIn("CLOUDFLARE_API_TOKEN", response.json()["error"])
        self.draw()
        denied = SimpleNamespace(status_code=403, text="sensitive")
        with patch.dict(os.environ, CLOUDFLARE_ACCOUNT_ID="a" * 32, CLOUDFLARE_API_TOKEN="sensitive"), \
                patch("requests.Session.request", return_value=denied):
            response = self.client.post(endpoint, params=NAME, json={"public": True})
            self.assertEqual(response.status_code, 400)
            self.assertIn("Pages Edit", response.json()["error"])
            self.assertNotIn("sensitive", response.text)

    def test_cloudflare_publishes_player_and_reuses_site_after_rename(self):
        import base64
        import os

        self.draw()
        endpoint = f"{API}/project/video/publish"
        self.assertEqual(self.client.post(endpoint, params=NAME).status_code, 400)
        projects, uploads, manifests = {}, {}, []
        token_seq = 0
        expired_once = False

        def request(method, url, *, headers, **kwargs):
            nonlocal token_seq, expired_once
            path = url.split("/client/v4/")[1]
            asset = path.startswith("pages/assets/")
            if asset and path.endswith("/upsert-hashes") and not expired_once:
                expired_once = True
                return SimpleNamespace(status_code=401, ok=False, text="expired")
            self.assertEqual(headers["Authorization"], "Bearer " + (f"upload-{token_seq}" if asset else "private"))
            payload = kwargs.get("json")
            status = 200
            if path.endswith("/projects"):
                self.assertNotIn(payload["name"], projects)
                result = projects[payload["name"]] = dict(payload, subdomain="example.pages.dev")
            elif path.endswith("/upload-token"):
                token_seq += 1
                result = {"jwt": f"upload-{token_seq}"}
            elif path.endswith("/check-missing"):
                result = [key for key in payload["hashes"] if key not in uploads]
            elif path.endswith("/upload"):
                for item in payload:
                    self.assertNotIn(item["key"], uploads)
                    uploads[item["key"]] = base64.b64decode(item["value"])
                result = None
            elif path.endswith("/upsert-hashes"):
                result = None
            elif path.endswith("/deployments"):
                manifests.append(json.loads(kwargs["files"]["manifest"][1]))
                result = {"latest_stage": {"name": "deploy", "status": "success"}}
            else:
                result = projects.get(path.split("/")[-1])
                status = 200 if result else 404
            return SimpleNamespace(status_code=status, ok=status == 200,
                                   json=lambda: {"success": True, "result": result})

        with patch.dict(os.environ, CLOUDFLARE_ACCOUNT_ID="a" * 32, CLOUDFLARE_API_TOKEN="private"), \
                patch("requests.Session.request", side_effect=request):
            expected = {"url": "https://example.pages.dev", "ready": True}
            for cached in (False, True):
                response = self.client.post(endpoint, params=NAME, json={"public": True, "progress": True})
                events = [json.loads(line) for line in response.iter_lines()]
                self.assertEqual(events[0]["stage"], "Packaging website")
                self.assertEqual(events[-1], expected)
                progress = [event for event in events if event.get("stage") == "Uploading"]
                self.assertEqual(progress[0]["done"], 0)
                self.assertEqual(progress[-1]["cached"], len(uploads) if cached else 0)
                self.assertEqual(progress[-1]["done"], 0 if cached else len(uploads))
                self.assertEqual(progress[-1]["bytes"], 0 if cached else sum(map(len, uploads.values())))
                self.assertEqual(progress[-1]["bytes"], progress[-1]["totalBytes"])
            self.assertEqual(self.client.post(endpoint, params=NAME, json={"public": True}).json(), expected)
        self.assertEqual(len(projects), 1)
        self.assertEqual(manifests, [manifests[0]] * 3)
        self.assertIn("/index.html", manifests[0])
        scene = json.loads(uploads[manifests[0]["/scene.json"]])
        self.assertEqual(uploads[manifests[0]["/" + scene["audio"]]], b"ID3")
        self.store.rename_soundstage_project(NAME["name"], "Renamed")
        self.assertIn(self.store.soundstage_pages_site("Renamed"), projects)
        self.store.create_soundstage_project(NAME["name"], {})
        self.assertNotIn(self.store.soundstage_pages_site(NAME["name"]), projects)

    def test_drawing_keeps_stills_that_play_with_the_mix_and_renders_nothing(self):
        refused = self.client.post(f"{API}/project/video/draw", params=NAME)
        self.assertIn("no shot plan", refused.json()["error"])
        run = self.draw()
        self.assertIsNone(run["error"])
        self.assertEqual(run["status"], "Drew 2 images.")
        name, engine, style, limit, continuity, values = self.renders[-1]
        self.assertEqual((name, engine, style, limit, continuity), (self.mix.name, "qwen", STYLE_PRESETS[DEFAULT_STYLE], 2, True))
        self.assertEqual(values, (8, -1))  # The Image tab's defaults until the studio hands its settings over.
        video = self.project()["video"]
        self.assertIsNone(video["latest"])  # Nothing is rendered until it is saved to Media.
        self.assertEqual(list(self.mix.parent.glob("*.mp4")), [])
        shots = video["stills"]["shots"]
        self.assertEqual([(shot["start"], shot["end"], shot["fade"], shot["beat"]) for shot in shots],
                         [(0.0, 4.0, 0.0, "The stall"), (4.0, 8.0, 0.5, "The radio")])
        still = self.client.get(shots[1]["url"])
        self.assertEqual((still.status_code, still.headers["content-type"]), (200, "image/jpeg"))
        self.assertIn("immutable", still.headers["cache-control"])
        thumb = self.client.get(shots[1]["url"] + "&thumb=true")
        self.assertEqual(thumb.status_code, 200)
        self.assertIn("immutable", thumb.headers["cache-control"])
        import io
        from PIL import Image
        with Image.open(io.BytesIO(thumb.content)) as image:
            self.assertLessEqual(image.width, 256)
            self.assertLessEqual(image.height, 144)
        self.assertEqual(self.client.get(f"{API}/video/still", params={**NAME, "file": "../secret.jpg"}).status_code, 404)

    def test_completed_images_are_served_while_the_next_shot_is_generating(self):
        from PIL import Image

        next_started, release = Event(), Event()
        calls = []

        def generate(*args):
            index = len(calls)
            calls.append(args)
            if index:
                next_started.set()
                if not release.wait(5):
                    raise RuntimeError("Timed out waiting for the intermediate-state check.")
            path = self.root / f"progressive-{index}.png"
            Image.new("RGB", (64, 36), "blue").save(path)
            yield [str(path)], "Complete"

        self.export.controller.generate = generate

        def progressive(result_name, engine, style, limit, continuity, orientation, only, *values):
            yield from visuals.draw_stills(self.export.controller, self.export.deps, result_name, engine,
                                          style, limit, continuity, orientation, *values, only=json.loads(only))

        self.export.generate = progressive
        self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_continuity": False}))
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME))
        try:
            self.assertTrue(next_started.wait(5))
            project = self.project()
            self.assertTrue(project["video_run"]["active"])
            shots = project["video"]["stills"]["shots"]
            self.assertEqual(len(shots), 1)
            self.assertEqual(self.client.get(shots[0]["url"]).status_code, 200)
        finally:
            release.set()
        self.assertIsNone(self.wait()["error"])
        self.assertEqual(len(self.project()["video"]["stills"]["shots"]), 2)

    def test_drawing_again_replaces_the_stills(self):
        first = self.draw() and self.project()["video"]["stills"]
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME))
        self.wait()
        second = self.project()["video"]["stills"]
        self.assertNotEqual(first["revision"], second["revision"])
        self.assertEqual(self.client.get(first["shots"][0]["url"]).status_code, 404)
        folder = visuals.stills_dir(self.mix, self.runtime.output_dir)
        self.assertEqual(len(list(folder.glob("*.jpg"))), 2)

    def test_export_uses_the_project_soundtrack_and_only_offers_the_matching_video(self):
        self.draw()
        old_video = self.mix.with_name(f"{self.mix.stem}_illustrated_original.mp4")
        old_video.write_bytes(b"original")
        track = "music_cue.mp3"
        with self.store.edit_soundstage_project(NAME["name"]) as data:
            data["background_music"] = track
        self.assertIsNone(self.project()["video"]["latest"])

        soundtrack = self.root / "scored.mp3"
        scored_video = self.mix.with_name(f"{self.mix.stem}_illustrated_scored.mp4")
        scored_video.write_bytes(b"scored")
        with patch("h3_ui.soundstage.page_video.mixed_audio", return_value=soundtrack) as mix, \
                patch.object(visuals, "render_video", return_value=scored_video) as render, \
                patch.object(visuals, "which"):
            self.ok(self.client.post(f"{API}/project/video/save", params=NAME))
            self.assertIsNone(self.wait()["error"])
        self.assertEqual(mix.call_args.args[0], str(self.mix))
        self.assertEqual(mix.call_args.args[1]["background_music"], track)
        self.assertEqual(render.call_args.kwargs["soundtrack"], soundtrack)
        latest = self.project()["video"]["latest"]
        self.assertEqual(self.client.get(latest["url"]).content, b"scored")
        updated = self.ok(self.client.patch(f"{API}/project/music", params=NAME, json={"music_volume": 30}))
        self.assertTrue(updated["music_pending"])
        self.assertEqual(updated["video"]["latest"], latest)
        self.assertEqual(self.client.get(latest["url"]).content, b"scored")

    def test_saving_to_media_renders_the_stills_on_request(self):
        refused = self.client.post(f"{API}/project/video/save", params=NAME)
        self.assertIn("Draw the images first", refused.json()["error"])
        self.draw()
        rendered = []

        def fake_render(audio, shots, images, output_dir, subtitles=None, size=None, **options):
            self.assertEqual(size, (1280, 720))  # drawn in the default landscape frame
            rendered.append(([(shot.first, shot.frames, shot.dissolve) for shot in shots], images, output_dir,
                             subtitles, options))
            video = Path(output_dir) / f"{Path(audio).stem}_illustrated_test_{len(rendered)}.mp4"
            video.write_bytes(b"MP4")
            return video

        def save():
            with patch.object(visuals, "render_video", fake_render), patch.object(visuals, "which", lambda name: name):
                self.ok(self.client.post(f"{API}/project/video/save", params=NAME))
                return self.wait()

        # Default export uses Cinematic styled dialogue on stage (50% avatar, 30% box) without duplicate ASS burn-in.
        run = save()
        self.assertIsNone(run["error"])
        self.assertIn("to Media", run["status"])
        shots, images, output_dir, subtitles, options = rendered[0]
        self.assertEqual(shots, [(0, 96, False), (96, 96, True)])
        self.assertTrue(all(Path(image).suffix == ".jpg" and Path(image).is_file() for image in images))
        self.assertEqual(Path(output_dir), self.mix.parent)
        self.assertIsNone(subtitles)
        self.assertIn("frame_batches", options)
        latest = self.project()["video"]["latest"]
        self.assertTrue(latest["current"])
        self.assertEqual((latest["subtitles"], latest["subtitle_style"]), (100, "cinema"))
        from h3_app.provenance import read_snapshot
        cinema_snap = read_snapshot(self.mix.parent / latest["file"])
        self.assertEqual(
            (cinema_snap["settings"]["subtitle_style"], cinema_snap["settings"]["avatar_size"],
             cinema_snap["settings"]["dialogue_opacity"]),
            ("cinema", 50, 30),
        )
        # Turning subtitles off in default Cinematic mode saves cleanly and remains current.
        self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_subtitles": False}))
        save()
        self.assertIsNone(rendered[1][3])
        self.assertNotIn("frame_batches", rendered[1][4])
        latest = self.project()["video"]["latest"]
        self.assertEqual((latest["subtitles"], latest["current"]), (0, True))
        # Classic mode burns ASS subtitles directly via FFmpeg at the chosen size.
        self.ok(self.client.patch(f"{API}/project/video", params=NAME,
                                  json={"video_subtitles": True, "video_subtitle_style": "classic"}))
        save()
        self.assertIn("{\\b1}Mia:{\\b0} Plums!", rendered[2][3])
        self.assertIn(",28,", rendered[2][3])
        self.assertNotIn("frame_batches", rendered[2][4])
        latest = self.project()["video"]["latest"]
        self.assertTrue(latest["current"])
        self.assertEqual((latest["subtitles"], latest["subtitle_style"]), (100, "classic"))
        # Larger subtitles, then none, are what the next videos get.
        self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_subtitle_size": 150}))
        save()
        self.assertIn(",42,", rendered[3][3])
        self.assertEqual(self.project()["video"]["latest"]["subtitles"], 150)
        self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_subtitles": False}))
        save()
        self.assertIsNone(rendered[4][3])
        latest = self.project()["video"]["latest"]
        self.assertEqual((latest["subtitles"], latest["current"]), (0, True))
        self.assertEqual(self.client.get(latest["url"]).content, b"MP4")

        snapshot = read_snapshot(self.mix.parent / latest["file"])
        self.assertEqual((snapshot["settings"]["source"], snapshot["settings"]["model"]), (self.mix.name, "qwen"))
        # New stills make the saved video an older one, to save again.
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME))
        self.wait()
        self.assertFalse(self.project()["video"]["latest"]["current"])

    def test_captured_image_settings_are_used_for_their_owner(self):
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        from h3_app.workspace_store import COOKIE

        owner = self.store.verify_owner(self.client.cookies.get(COOKIE))
        self.export.settings[owner] = {"qwen__steps": 20, "qwen__seed": 7}
        self.export.settings["someone-else"] = {"qwen__steps": 99}
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME))
        self.wait()
        self.assertEqual(self.renders[-1][5], (20, 7))
        self.assertEqual(self.drawn_orientation, "landscape")

    def test_without_a_mix_there_is_nothing_to_draw(self):
        self.store.save_soundstage_project("Draft", {"text": "Mia: Hi.", "shown_slots": 1})
        refused = self.client.post(f"{API}/project/video/draw", params={"name": "Draft"}, json={})
        self.assertIn("Speak the project", refused.json()["error"])
        self.assertEqual(self.client.get(f"{API}/video", params={"name": "Draft"}).status_code, 404)

    def test_workshop_plan_is_shared_edited_and_adapted_after_speech(self):
        from h3_ui.soundstage.project_visuals import planning_export

        self.store.save_soundstage_project("Draft", {"text": "Mia: Plums!", "shown_slots": 1, "video_limit": 2})
        app = FastAPI()
        install_owner_cookie(app, self.store)
        handlers = SoundstageHandlers(SoundstageServices(lambda: self.runtime, None, None, None))
        install_soundstage_page(app, SoundstageActions.of(handlers, interrupt=None), store=self.store,
                                output_dir=self.runtime.output_dir, takes_dir=lambda: self.root / "takes",
                                runtime_config=lambda: self.runtime, gpu=False,
                                video_export=planning_export(self.runtime))
        client = TestClient(app)
        self.assertIsNotNone(client.get(f"{API}/boot").json()["video"])
        plan = {"shots": [{"cue": 0, "offset": offset, "transition": "cut", "beat": "Plums", "prompt": "Plums on a stall."}
                          for offset in (0, 0.5)]}
        args = {"name": "Draft"}
        applied = self.ok(client.post(f"{API}/project/video/reply", params=args, json={"reply": json.dumps(plan)}))
        self.assertTrue(applied["video"]["timing_pending"])
        self.assertEqual(len(applied["video"]["plan"]["rows"]), 2)
        self.ok(client.patch(f"{API}/project/video/shot", params=args, json={"index": 1, "prompt": "A bright plum."}))
        saved = self.store.soundstage_project("Draft")[0]["visual_plan"]
        self.assertEqual(saved["plan"]["shots"][1]["prompt"], "A bright plum.")
        # Project reads project the newer Workshop plan without publishing over Studio.
        visuals.write_plan(self.mix, "old style", 2, PLAN)
        self.store.mark_soundstage_generated("Draft", str(self.mix))
        project = self.ok(self.client.get(f"{API}/project", params=args))
        self.assertEqual(project["video"]["plan"]["rows"][1]["start"], 1)
        self.assertEqual(project["video"]["plan"]["rows"][1]["prompt"], "A bright plum.")
        self.assertEqual(visuals.read_plan(self.mix)["style"], "old style")

    def auto_client(self, speak_callback=None, *, prepare_callback=None, interrupt=None):
        from dataclasses import replace
        from h3_app.generation.results import GenerationUpdate
        from h3_ui.soundstage.controls import SOUNDSTAGE_SOUND_SLOTS, SOUNDSTAGE_VOICE_SLOTS

        def speak(*values, publish, **options):
            yield GenerationUpdate(str(self.mix), "Done.")

        def prepare(*values):
            yield (*[gr.skip()] * (3 * SOUNDSTAGE_VOICE_SLOTS), "Ready.",
                   *[gr.skip()] * (2 * SOUNDSTAGE_SOUND_SLOTS), "Ready.", "Ready.")

        handlers = SoundstageHandlers(SoundstageServices(lambda: self.runtime, None, None, None))
        actions = replace(SoundstageActions.of(handlers, interrupt=None), generate_soundstage=speak_callback or speak,
                          prepare_soundstage_cast=prepare_callback or prepare)
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_soundstage_page(app, actions, store=self.store, output_dir=self.runtime.output_dir,
                                takes_dir=lambda: self.root / "takes", runtime_config=lambda: self.runtime,
                                video_export=self.export, interrupt=interrupt)
        return TestClient(app)

    def anchored_images(self):
        from PIL import Image
        plan = {"shots": [dict(cue=0, offset=offset, transition="cut", beat="Plums", prompt="A plum stall.")
                          for offset in (0, .5)]}
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(plan)}))
        shots = visuals.plan_shots_for(visuals.read_plan(self.mix), 8, STYLE_PRESETS[DEFAULT_STYLE])
        images = []
        for index in range(2):
            file = self.root / f"kept-{index}.png"
            Image.new("RGB", (32, 18), "red").save(file)
            images.append(file)
        visuals.keep_stills(self.mix, self.runtime.output_dir, shots, images, {}, total_frames=8 * 24)
        return visuals.read_stills(self.mix, self.runtime.output_dir)

    def test_auto_wording_fix_reuses_the_storyboard_and_images_on_the_new_mix(self):
        from h3_app.generation.results import GenerationUpdate
        record = self.anchored_images()
        original_ids = [row["id"] for row in self.store.soundstage_project("Night Market")[0]["visual_plan"]["plan"]["shots"]]
        with self.store.edit_soundstage_project("Night Market") as data:
            data.update(text="Mia: Fresh plums!", prepared=False, auto_illustrate=True)
        updated_mix = self.mix.with_name("corrected.mp3")
        updated_mix.write_bytes(b"ID3")
        write_snapshot(updated_mix, {"family": SOUNDSTAGE_FAMILY, "settings": {"duration": 6,
            "chunks": [dict(name="Mia", text="Fresh plums!", start=0, end=4)]}})

        def speak(*values, publish, **options):
            yield GenerationUpdate(str(updated_mix), "Done.")

        client = self.auto_client(speak)
        with patch("h3_ui.soundstage.page_video.plan_shots") as planner, \
                patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text") as writer:
            self.ok(client.post(f"{API}/auto", params=NAME, json={}))
            run = self.wait_auto(client)
        self.assertIsNone(run["error"], run)
        planner.assert_not_called()
        writer.assert_not_called()
        self.assertEqual(self.renders, [])
        migrated = visuals.read_stills(updated_mix, self.runtime.output_dir)
        self.assertEqual([item["shot_id"] for item in migrated["shots"]], original_ids)
        self.assertEqual(migrated["total_frames"], 6 * 24)
        for before, after in zip(record["shots"], migrated["shots"]):
            self.assertEqual((visuals.stills_dir(self.mix, self.runtime.output_dir) / before["image"]).read_bytes(),
                             (visuals.stills_dir(updated_mix, self.runtime.output_dir) / after["image"]).read_bytes())

    def test_video_payload_uses_the_supplied_snapshot_after_a_competing_edit(self):
        from h3_ui.soundstage.page_video import video_payload
        self.anchored_images()
        snapshot = self.store.soundstage_project("Night Market")[0]
        expected = snapshot["visual_plan"]["plan"]["shots"][0]["prompt"]
        with self.store.edit_soundstage_project("Night Market") as current:
            current["visual_plan"]["plan"]["shots"][0]["prompt"] = "A newer illustration."
        with patch.object(self.store, "soundstage_project", side_effect=AssertionError("unexpected reread")), \
             patch.object(self.store, "edit_soundstage_project", side_effect=AssertionError("unexpected write")):
            video = video_payload("Night Market", snapshot, str(self.mix), self.export, store=self.store)
        self.assertEqual(video["plan"]["rows"][0]["prompt"], expected)

    def test_alignment_repair_moves_existing_images_without_redrawing(self):
        record = self.anchored_images()
        write_snapshot(self.mix, {"family": SOUNDSTAGE_FAMILY, "settings": {"duration": 8,
            "chunks": [dict(name="Mia", text="Plums!", start=0, end=4)]}})
        with patch.object(visuals, "write_plan", side_effect=AssertionError("unexpected plan write")), \
             patch.object(visuals, "rebind_stills", side_effect=AssertionError("unexpected stills write")):
            for _ in range(2):
                project = self.project()
                self.assertEqual([shot["start"] for shot in project["video"]["stills"]["shots"]], [0, 2])
        self.assertEqual(visuals.read_stills(self.mix, self.runtime.output_dir), record)
        from h3_ui.soundstage.project_visuals import planning_mix
        planning_mix("Night Market", {}, str(self.mix), self.export, store=self.store)
        moved = visuals.read_stills(self.mix, self.runtime.output_dir)
        self.assertEqual([item["first_frame"] for item in moved["shots"]], [0, 48])
        self.assertNotEqual(moved["revision"], record["revision"])
        self.assertEqual([item["image"] for item in moved["shots"]], [item["image"] for item in record["shots"]])
        self.assertEqual(project["video"]["plan"]["counts"], {"drawn": 2, "changed": 0, "todo": 0})

    def test_auto_wording_fix_without_illustrations_does_not_rewrite_the_script(self):
        with self.store.edit_soundstage_project("Night Market") as data:
            data.update(text="Mia: Fresh plums!", prepared=False, auto_illustrate=False)
        client = self.auto_client()
        with patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text") as writer:
            self.ok(client.post(f"{API}/auto", params=NAME, json={}))
            run = self.wait_auto(client)
        self.assertIsNone(run["error"], run)
        writer.assert_not_called()

    def test_numeric_tags_and_cast_names_share_cue_identity(self):
        from h3_ui.soundstage.project_visuals import can_reuse_script, project_cues
        from h3_app.soundstage.visual_plan import check_plan_reply
        from h3_app.soundstage.visual_timing import preview_settings
        data = {"text": "<|speaker:0|> Plums!", "voice_0_save_name": "Mia", "shown_slots": 1}
        cues = project_cues(data, lambda: self.runtime)
        self.assertEqual(cues, [dict(speaker="Mia", text="Plums!")])
        plan, _ = check_plan_reply(json.dumps({"shots": [dict(cue=0, offset=0, beat="Market",
            prompt="A plum stall.", transition="cut")]}), preview_settings(data["text"], cues=cues), 1)
        data.update(text="<|speaker:0|> Fresh plums!", visual_plan={"plan": plan})
        self.assertTrue(can_reuse_script(data, runtime=lambda: self.runtime))

    def test_speaker_edits_do_not_relabel_the_plan_playing_with_older_audio(self):
        self.anchored_images()
        with self.store.edit_soundstage_project("Night Market") as data:
            data.update(text="Leo: Plums!", prepared=False)
        project = self.project()
        self.assertNotIn("error", project["video"]["plan"])
        self.assertEqual(project["result"]["lines"][0]["speaker"], "Mia")
        saved = self.store.soundstage_project("Night Market")[0]["visual_plan"]["plan"]
        self.assertEqual(saved["script_cues"], [dict(speaker="Mia", text="Plums!")])

    def test_invalid_saved_plan_does_not_replace_the_last_valid_sidecar(self):
        self.anchored_images()
        before = visuals.read_plan(self.mix)
        with self.store.edit_soundstage_project("Night Market") as data:
            data["visual_plan"]["plan"]["shots"][0]["prompt"] = ""
        project = self.project()
        self.assertTrue(project["video"]["plan"]["error"])
        self.assertEqual(project["video"]["plan"]["rows"], [])
        self.assertEqual(visuals.read_plan(self.mix), before)

    def wait_auto(self, client, batch=False):
        for _ in range(300):
            data = client.get(f"{API}/batch" if batch else f"{API}/run", params=NAME).json()
            run = data.get("batch" if batch else "run")
            if run and not run["active"]:
                return run
            time.sleep(0.02)
        self.fail("Auto did not finish.")

    def cloud_project(self):
        self.export.engines.append(("GPT Image", "gpt_image"))
        self.store.mark_soundstage_generated("Night Market", "")
        with self.store.edit_soundstage_project("Night Market") as data:
            data.update(prepared=True, auto_illustrate=True, video_engine="gpt_image")
        plan = {"shots": [dict(cue=0, offset=offset, transition="cut", beat="Plums", prompt="A plum stall.")
                          for offset in (0, .5)]}
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(plan)}))

    def test_auto_cloud_draw_overlaps_cast_and_speech_then_binds_stills(self):
        from PIL import Image
        from h3_app.generation.results import GenerationUpdate
        from h3_ui.soundstage.controls import SOUNDSTAGE_SOUND_SLOTS, SOUNDSTAGE_VOICE_SLOTS

        self.cloud_project()
        drawing, speaking = Event(), Event()

        def prepare(*values):
            self.assertTrue(drawing.wait(3), "cloud drawing did not start during cast")
            yield (*[gr.skip()] * (3 * SOUNDSTAGE_VOICE_SLOTS), "Ready.",
                   *[gr.skip()] * (2 * SOUNDSTAGE_SOUND_SLOTS), "Ready.", "Ready.")

        def speak(*values, publish, **options):
            speaking.set()
            yield GenerationUpdate(str(self.mix), "Done.")

        def draw(result, engine, style, limit, continuity, orientation, only, *values, mix):
            audio, settings = mix
            self.assertTrue(settings["untimed"])
            self.assertEqual(json.loads(only), "missing")
            drawing.set()
            self.assertTrue(speaking.wait(3), "cloud drawing blocked GPU speech")
            shots = visuals.plan_shots_for(visuals.read_plan(audio), settings["duration"], style, orientation)
            images = []
            for index in range(len(shots)):
                image = self.root / f"cloud-{index}.png"
                Image.new("RGB", (64, 36), "green").save(image)
                images.append(image)
            visuals.keep_stills(audio, self.runtime.output_dir, shots, images, {},
                                total_frames=settings["duration"] * visuals.FPS)
            yield str(audio), "Drawn."

        self.export.generate = draw
        client = self.auto_client(speak, prepare_callback=prepare)
        self.ok(client.post(f"{API}/auto", params=NAME, json={}))
        run = self.wait_auto(client)
        self.assertIsNone(run["error"], run)
        self.assertTrue(drawing.is_set() and speaking.is_set())
        stills = visuals.read_stills(self.mix, self.runtime.output_dir)
        self.assertEqual(len(stills["shots"]), 2)
        self.assertEqual(stills["shots"][1]["first_frame"], visuals.FPS)

    def test_auto_cloud_failure_still_publishes_speech(self):
        self.cloud_project()

        def fail(*args, mix):
            raise RuntimeError("Image provider unavailable")

        self.export.generate = fail
        client = self.auto_client()
        self.ok(client.post(f"{API}/auto", params=NAME, json={}))
        run = self.wait_auto(client)
        self.assertIn("Image provider unavailable", run["error"])
        self.assertEqual(self.store.soundstage_project("Night Market")[1], str(self.mix))

    def test_auto_cloud_plans_from_current_script_and_honors_disabled_override(self):
        self.export.engines.append(("GPT Image", "gpt_image"))
        with self.store.edit_soundstage_project("Night Market") as data:
            data.update(prepared=True, auto_illustrate=True, video_engine="gpt_image")
        plan = {"shots": [dict(cue=0, offset=offset, transition="cut", beat="Plums", prompt="A plum stall.")
                          for offset in (0, .5)]}
        calls = []

        def draw(*args, mix):
            calls.append(mix[1]["untimed"])
            yield gr.skip(), "Done."

        self.export.generate = draw
        client = self.auto_client()
        with patch("h3_ui.soundstage.page_video.plan_shots", return_value=(plan, [])) as planner:
            self.ok(client.post(f"{API}/auto", params=NAME, json={"illustrate": False}))
            self.assertIsNone(self.wait_auto(client)["error"])
            planner.assert_not_called()
            self.ok(client.post(f"{API}/auto", params=NAME, json={}))
            run = self.wait_auto(client)
            self.assertIsNone(run["error"], run)
            planner.assert_called_once()
            self.assertTrue(planner.call_args.args[0]["untimed"])
            self.assertEqual(calls, [True])

    def test_interrupt_auto_stops_cloud_and_gpu_jobs(self):
        from h3_app.generation.results import GenerationUpdate

        self.cloud_project()
        drawing, speaking, release = Event(), Event(), Event()
        interrupted = {}

        def draw(*args, mix):
            drawing.set()
            release.wait(5)
            yield gr.skip(), "Stopped."

        def speak(*values, publish, **options):
            speaking.set()
            release.wait(5)
            yield GenerationUpdate(str(self.mix), "Stopped.")

        def interrupt(session, *, family, job_id):
            interrupted[family] = job_id
            return "Stopping."

        self.export.generate = draw
        client = self.auto_client(speak, interrupt=interrupt)
        self.ok(client.post(f"{API}/auto", params=NAME, json={}))
        try:
            self.assertTrue(drawing.wait(3) and speaking.wait(3))
            run = self.ok(client.get(f"{API}/run", params=NAME))["run"]
            self.assertIn("Cloud illustrations", run["status"])
            self.ok(client.post(f"{API}/interrupt", params=NAME))
        finally:
            release.set()
            run = self.wait_auto(client)
        self.assertTrue(run["stop_requested"])
        self.assertEqual(set(interrupted), {"drama3", "drama3_visuals"})
        self.assertEqual(len(set(interrupted.values())), 2)

    def test_auto_illustrations_reuse_existing_plan_even_with_another_minimum(self):
        from h3_app.generation.results import GenerationUpdate

        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        with self.store.edit_soundstage_project("Night Market") as data:
            data.update(prepared=True, auto_illustrate=True, video_limit=64)
        order = []

        def speak(*values, publish, **options):
            yield GenerationUpdate(str(self.mix), "Done.")
            order.append("speech finished")

        def draw(*args):
            order.append("local drawing")
            yield from self.fake_export(*args)

        self.export.generate = draw
        client = self.auto_client(speak)
        with patch("h3_ui.soundstage.page_video.plan_shots") as planner:
            self.ok(client.post(f"{API}/auto", params=NAME, json={}))
            run = self.wait_auto(client)
        self.assertIsNone(run["error"])
        planner.assert_not_called()
        self.assertEqual(order, ["speech finished", "local drawing"])
        self.assertEqual(len(self.renders), 1)
        self.assertEqual(self.drawn_only, "missing")
        self.assertEqual(self.store.soundstage_project("Night Market")[0]["video_limit"], 2)

    def test_batch_option_plans_and_draws_after_speech(self):
        with self.store.edit_soundstage_project("Night Market") as data:
            data.update(prepared=True, auto_illustrate=False)
        client = self.auto_client()
        with patch("h3_ui.soundstage.page_video.plan_shots", return_value=(PLAN, [None, None])) as planner:
            self.ok(client.post(f"{API}/batch", json={"names": ["Night Market"], "illustrate": True}))
            batch = self.wait_auto(client, batch=True)
        self.assertEqual(batch["items"][0]["state"], "done", batch)
        planner.assert_called_once()
        self.assertEqual(len(self.renders), 1)

    def test_auto_preserves_the_script_of_an_untimed_workshop_plan(self):
        self.store.mark_soundstage_generated("Night Market", "")
        self.store.save_soundstage_project("Night Market", {"text": "Mia: Plums!", "video_limit": 2,
                                                            "auto_illustrate": True, "prepared": False})
        plan = {"shots": [dict(cue=0, offset=offset, transition="cut", beat="Plums", prompt="A plum stall.")
                          for offset in (0, 0.5)]}
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(plan)}))
        client = self.auto_client()
        with patch("h3_ui.soundstage.page_video.plan_shots") as planner, \
                patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text") as writer:
            self.ok(client.post(f"{API}/auto", params=NAME, json={}))
            run = self.wait_auto(client)
        self.assertIsNone(run["error"])
        planner.assert_not_called()
        writer.assert_not_called()
        self.assertEqual(len(self.renders), 1)

    def test_changed_or_cleared_workshop_script_stays_editable_and_rejects_stale_plan_edits(self):
        self.store.mark_soundstage_generated("Night Market", "")
        plan = {"shots": [dict(cue=0, offset=offset, transition="cut", beat="Plums", prompt="A plum stall.")
                          for offset in (0, 0.5)]}
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(plan)}))
        for text in ("Mia: A different story.", ""):
            with self.subTest(text=text):
                with self.store.edit_soundstage_project("Night Market") as data:
                    data["text"] = text
                project = self.project()
                self.assertEqual(project["video"]["plan"]["rows"], [])
                self.assertTrue(project["video"]["plan"]["error"])
                reply = self.client.patch(f"{API}/project/video/shot", params=NAME,
                                          json={"index": 0, "prompt": "Changed image."})
                self.assertEqual(reply.status_code, 400)
                saved = self.store.soundstage_project("Night Market")[0]["visual_plan"]
                self.assertEqual(saved["plan"]["shots"][0]["prompt"], "A plum stall.")

    def test_auto_blocks_manual_planning_pasting_and_edits_until_drawing_finishes(self):
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        with self.store.edit_soundstage_project("Night Market") as data:
            data.update(prepared=True, auto_illustrate=True)
        started, release = Event(), Event()
        generate = self.export.generate

        def slow_draw(*args):
            started.set()
            release.wait(10)
            yield from generate(*args)

        self.export.generate = slow_draw
        client = self.auto_client()
        try:
            self.ok(client.post(f"{API}/auto", params=NAME, json={}))
            self.assertTrue(started.wait(5))
            for route, body in (("plan", {}), ("reply", {"reply": json.dumps(PLAN)})):
                reply = client.post(f"{API}/project/video/{route}", params=NAME, json=body)
                self.assertEqual(reply.status_code, 400, reply.text)
                self.assertIn("Wait for speech or Auto", reply.json()["error"])
            reply = client.patch(f"{API}/project/video/shot", params=NAME,
                                 json={"index": 0, "prompt": "An unrelated image."})
            self.assertEqual(reply.status_code, 400)
        finally:
            release.set()
        self.assertIsNone(self.wait_auto(client)["error"])

    def test_refresh_with_an_old_snapshot_cannot_restore_a_superseded_plan(self):
        from h3_ui.soundstage.project_visuals import planning_mix, save_project_plan

        save_project_plan(self.store, "Night Market", self.mix, "comic", 2, PLAN)
        old_data = self.store.soundstage_project("Night Market")[0]
        updated = {**PLAN, "shots": [{**row, "prompt": "A newly chosen image."} for row in PLAN["shots"]]}
        save_project_plan(self.store, "Night Market", self.mix, "comic", 2, updated)
        planning_mix("Night Market", old_data, str(self.mix), self.export, store=self.store)
        self.assertEqual([row["prompt"] for row in visuals.read_plan(self.mix)["plan"]["shots"]],
                         [row["prompt"] for row in updated["shots"]])

    def test_plan_rows_carry_status_and_edits_mark_shots_changed(self):
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        plan = self.project()["video"]["plan"]
        self.assertEqual([(row["index"], row["status"], row["image"], row["subjects"]) for row in plan["rows"]],
                         [(0, "todo", None, ["Mia"]), (1, "todo", None, [])])
        self.assertEqual(plan["counts"], {"drawn": 0, "changed": 0, "todo": 2})
        self.assertEqual([(item["kind"], item["key"], item["anchor"], item["uses"]) for item in plan["subjects"]],
                         [("characters", "Mia", "yellow raincoat", 1)])

        edited = self.ok(self.client.patch(f"{API}/project/video/shot", params=NAME,
                                           json={"index": 1, "prompt": " A radio  glowing. ", "transition": "Cut"}))
        row = edited["video"]["plan"]["rows"][1]
        self.assertEqual((row["prompt"], row["transition"]), ("A radio glowing.", "Cut"))
        looks = self.ok(self.client.patch(f"{API}/project/video/subject", params=NAME,
                                          json={"kind": "characters", "key": "Mia", "anchor": "green coat"}))
        self.assertEqual(looks["video"]["plan"]["subjects"][0]["anchor"], "green coat")
        refused = self.client.patch(f"{API}/project/video/shot", params=NAME, json={"index": 5, "prompt": "x"})
        self.assertIn("not in the current shot plan", refused.json()["error"])

    def test_effect_edits_persist_without_invalidating_images(self):
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME))
        self.wait()
        before = self.project()["video"]
        edited = self.ok(self.client.patch(f"{API}/project/video/shot", params=NAME,
                                          json={"index": 0, "effects": ["push_in", "rain"]}))["video"]
        self.assertEqual(edited["plan"]["rows"][0]["effects"], ["push_in", "rain"])
        self.assertEqual(edited["stills"]["shots"][0]["effects"], ["push_in", "rain"])
        self.assertEqual(edited["stills"]["revision"], before["stills"]["revision"])
        first_effects = edited["effects_revision"]
        self.assertNotEqual(first_effects, before["effects_revision"])
        self.assertEqual(edited["plan"]["counts"], before["plan"]["counts"])
        self.assertEqual(self.project()["video"]["plan"]["rows"][0]["effects"], ["push_in", "rain"])
        for kind, effect in (("lighting", "lightning"), ("atmosphere", "snow"), ("camera", "")):
            edited = self.ok(self.client.patch(f"{API}/project/video/shot", params=NAME,
                                              json={"index": 0, "effect_kind": kind, "effect": effect}))["video"]
        self.assertEqual(edited["plan"]["rows"][0]["effects"], ["snow", "lightning"])
        self.assertEqual(edited["stills"]["revision"], before["stills"]["revision"])
        self.assertNotEqual(edited["effects_revision"], first_effects)
        invalid = self.client.patch(f"{API}/project/video/shot", params=NAME,
                                    json={"index": 0, "effect_kind": "camera", "effect": "rain"})
        self.assertIn("selected category", invalid.json()["error"])
        self.assertEqual(self.client.get("/soundstage/effects.js").status_code, 200)
        self.assertEqual(self.client.get("/soundstage/effects_webgpu.js").status_code, 200)
        self.assertTrue(edited["effects_enabled"])
        self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_effects": False}))
        self.assertFalse(self.project()["video"]["effects_enabled"])
        self.assertFalse(self.project()["video"]["effects_override_reduced_motion"])
        self.ok(self.client.patch(f"{API}/project/video", params=NAME,
                                 json={"video_effects": True, "video_effects_override_reduced_motion": True}))
        self.assertTrue(self.project()["video"]["effects_override_reduced_motion"])

    def test_save_snapshots_visual_effects_and_respects_the_player_toggle(self):
        self.draw()
        # Use classic subtitles so only visual effects control browser-stage capture in this test.
        self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_subtitle_style": "classic"}))
        self.ok(self.client.patch(f"{API}/project/video/shot", params=NAME,
                                  json={"index": 1, "effects": ["flash"]}))
        expected = self.project()["video"]

        def fake_render(audio, shots, images, output_dir, **options):
            video = output_dir / f"{audio.stem}_illustrated_{uuid.uuid4().hex[:8]}.mp4"
            video.write_bytes(b"MP4")
            return video

        with patch.object(visuals, "render_video", side_effect=fake_render) as encode, patch.object(visuals, "which"):
            self.ok(self.client.post(f"{API}/project/video/save", params=NAME))
            finished = self.wait()
            self.assertIsNone(finished["error"])
            self.assertGreaterEqual(finished["elapsed_seconds"], 0)
            self.assertEqual(finished["rendered_seconds"], 8.0)
            self.assertEqual(self.project()["video_run"]["elapsed_seconds"], finished["elapsed_seconds"])
            self.assertIn("frame_batches", encode.call_args.kwargs)
            self.assertIsNone(encode.call_args.kwargs.get("subtitles"))
            latest = self.project()["video"]["latest"]
            self.assertEqual(latest["effects_revision"], expected["effects_revision"])

            self.ok(self.client.patch(f"{API}/project/video/shot", params=NAME,
                                      json={"index": 1, "effects": ["vignette"]}))
            changed = self.project()["video"]
            self.assertEqual(changed["stills"]["revision"], expected["stills"]["revision"])
            self.assertNotEqual(changed["effects_revision"], latest["effects_revision"])

            self.ok(self.client.post(f"{API}/project/video/save", params=NAME, json={"include_effects": False}))
            self.assertIsNone(self.wait()["error"])
            self.assertNotIn("frame_batches", encode.call_args.kwargs)
            self.assertTrue(encode.call_args.kwargs.get("subtitles"))
            self.assertIsNone(self.project()["video"]["latest"]["effects_revision"])

    def test_script_effects_follow_the_spoken_or_estimated_clock(self):
        from h3_app.soundstage.results import result_settings, script_fingerprint

        source = "Mia: Plums!"
        settings = {**result_settings(self.mix), "script_mode": "Basic",
                    "script_fingerprint": script_fingerprint(source)}
        write_snapshot(self.mix, {"family": SOUNDSTAGE_FAMILY, "settings": settings})
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))

        def preview(text):
            return self.ok(self.client.post(f"{API}/preview", params=NAME,
                                            json={"text": text, "script_mode": "Basic"}))

        self.assertNotIn("effects", preview(source))
        self.ok(self.client.patch(f"{API}/project/video/shot", params=NAME, json={"index": 1, "effects": ["rain"]}))
        actual = preview(source)
        self.assertTrue(actual["actual"])
        self.assertEqual(actual["effects"], [{"index": 1, "start": 4, "end": 8, "effects": ["rain"]}])
        estimated = preview("Mia: Fresh plums!")
        self.assertNotIn("actual", estimated)
        effect, = estimated["effects"]
        self.assertEqual(effect["end"], estimated["duration"])
        self.assertGreater(effect["start"], 0)
        self.assertLess(effect["start"], 4)
        self.assertNotIn("effects", preview(source + "\nLeo: Thanks!"))

    def test_examples_replace_the_previous_plan_and_load_effects_before_speech(self):
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        old_plan = visuals.read_plan(self.mix)
        with self.store.edit_soundstage_project(NAME["name"]) as data:
            data.update(background_music="old_music.mp3", music_volume=27,
                        applied_music={"background_music": "old_music.mp3"})
        for lang, opening_effect in (("en", "rain"), ("zh", "snow"), ("zh-latest", "rain")):
            with self.subTest(lang=lang):
                loaded = self.ok(self.client.post(f"{API}/project/example", params=NAME, json={"example": lang}))
                self.assertIsNone(loaded["result"])
                self.assertFalse(loaded["background_music"])
                self.assertTrue(loaded["music_settings"]["music_enabled"])
                self.assertEqual(loaded["music_settings"]["music_volume"], 27)
                video = loaded["video"]
                self.assertTrue(video["timing_pending"])
                self.assertEqual(video["limit"], 16)
                rows = video["plan"]["rows"]
                self.assertEqual(len(rows), 16)
                self.assertEqual(rows[0]["effects"], [opening_effect, "push_in"])
                self.assertEqual(self.project()["video"]["plan"], video["plan"])
                preview = self.ok(self.client.post(f"{API}/preview", params=NAME, json=loaded["script"]))
                self.assertEqual([clip["index"] for clip in preview["effects"]],
                                 [row["index"] for row in rows if row["effects"]])
        self.assertTrue(self.mix.is_file())
        self.assertEqual(visuals.read_plan(self.mix), old_plan)

    def test_workshop_finds_studio_audio_and_illustrations_through_shared_media_links(self):
        from h3_workshop import link_studio_media

        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        list(self.fake_export(self.mix.name, "qwen", "ink wash", 2, True, "landscape", '"all"'))
        self.runtime.comfy_dir = self.root / "cpu-app" / "ComfyUI"
        alias = self.runtime.comfy_dir / "output" / self.mix.relative_to(self.runtime.output_dir)
        self.store.mark_soundstage_generated("Night Market", str(alias))
        self.assertIsNone(self.project()["result"])
        try:
            link_studio_media(self.runtime)
        except OSError as exc:
            self.skipTest(f"Directory symlinks unavailable: {exc}")
        link_studio_media(self.runtime)  # Startup may prepare the same paths more than once.
        project = self.project()
        self.assertEqual(project["result"]["file"], self.mix.name)
        self.assertEqual(len(project["video"]["stills"]["shots"]), 2)
        self.assertEqual(self.client.get(f"{API}/audio", params=NAME).content, self.mix.read_bytes())
        self.assertEqual(self.client.get(project["video"]["stills"]["shots"][0]["url"]).status_code, 200)

    def test_drawing_some_shots_passes_which_ones(self):
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME, json={"only": [1]}))
        self.wait()
        self.assertEqual(self.drawn_only, [1])
        for only in ("some", []):
            refused = self.client.post(f"{API}/project/video/draw", params=NAME, json={"only": only})
            self.assertIn("missing ones", refused.json()["error"])

    def test_batch_effects_allow_unmasked_lighting_and_protect_manual_edits(self):
        from h3_app.soundstage import effect_enhancement
        from h3_ui.soundstage import effects_pass

        item = dict(shot_id="a", index=0, start=2, end=7, beat="Moon over wet tiles", regions=None,
                    default=[], applied=[], manual=False, normal_file="fallback.normal.png")
        sounds = [dict(name="bell", start=3), dict(name="later", start=7)]
        shots, token = effects_pass.prompt_input([item, dict(item, shot_id="b", manual=True)], sounds)
        self.assertEqual([s["shot_id"] for s in shots], ["a"])
        self.assertEqual(shots[0]["regions"], [])
        self.assertTrue(shots[0]["normal_map"])
        self.assertEqual(shots[0]["sounds"], [dict(name="bell", loop=False, onset_s=1)])
        light = dict(preset="light_3d", mode="full_frame", light_type="directional",
                     light_motion="breathe", anchor=[0.8, 0.15], color="moonlight")
        reply = dict(revision=token, shots=[dict(shot_id="a", action="replace", effects=[light])])
        self.assertEqual(effect_enhancement.check_reply(json.dumps(reply), shots, token)[0]["effects"], [light])
        light.update(mode="emit", region_id="missing")
        self.assertEqual(effect_enhancement.check_reply(json.dumps(reply), shots, token)[0]["action"], "skip")

    def test_multi_region_effect_enhancement_contract_and_inventory(self):
        from PIL import Image
        from h3_app.soundstage import effect_enhancement
        from h3_app.errors import H3Error
        from h3_ui.soundstage import effect_regions, effects_pass

        regions = {"region_1", "region_2"}
        self.assertEqual(
            effect_enhancement.check_stack(
                [{"preset": "rain", "mode": "inside", "region_ids": ["region_1", "region_2", "region_1"]}],
                regions,
            ),
            [{"preset": "rain", "mode": "inside", "region_ids": ["region_1", "region_2"]}],
        )
        self.assertEqual(
            effect_enhancement.check_stack(
                [{"preset": "rain", "mode": "inside", "region_ids": ["region_1"]}],
                regions,
            ),
            [{"preset": "rain", "mode": "inside", "region_id": "region_1"}],
        )
        for bad in (
            [{"preset": "rain", "mode": "inside", "region_ids": ["region_1", "missing"]}],
            [{"preset": "rain", "mode": "inside", "region_ids": []}],
            [{"preset": "rain", "mode": "inside", "region_id": "region_1", "region_ids": ["region_1", "region_2"]}],
            [{"preset": "push_in", "mode": "inside", "region_ids": ["region_1", "region_2"]}],
        ):
            with self.assertRaises(H3Error):
                effect_enhancement.check_stack(bad, regions)

        ten_layers = [{"preset": "rain", "mode": "full_frame", "intensity": 0.1 * i} for i in range(1, 11)]
        self.assertEqual(len(effect_enhancement.check_stack(ten_layers, regions)), 10)
        self.assertEqual(
            effect_enhancement.check_stack(
                [{"preset": "rain", "mode": "full_frame", "intensity": 0.5, "feather": 8}],
                regions,
            ),
            [{"preset": "rain", "mode": "full_frame", "intensity": 0.5}],
        )
        self.assertEqual(
            effect_enhancement.check_stack(
                [{"presets": ["push_in", "lightning", "rain"], "mode": "full_frame", "intensity": 0.7}],
                regions,
            ),
            [
                {"preset": "push_in", "mode": "full_frame"},
                {"preset": "lightning", "mode": "full_frame", "intensity": 0.7},
                {"preset": "rain", "mode": "full_frame", "intensity": 0.7},
            ],
        )
        self.assertEqual(
            effect_enhancement.check_stack(
                [{"presets": ["rain", "cold_tint"], "mode": "inside", "region_ids": ["region_1", "region_2"],
                  "intensity": 0.8, "feather": 4}],
                regions,
            ),
            [
                {"preset": "rain", "mode": "inside", "region_ids": ["region_1", "region_2"], "intensity": 0.8, "feather": 4},
                {"preset": "cold_tint", "mode": "inside", "region_ids": ["region_1", "region_2"], "intensity": 0.8, "feather": 4},
            ],
        )
        for bad in (
            [{"preset": "rain", "presets": ["rain"], "mode": "full_frame"}],
            [{"presets": [], "mode": "full_frame"}],
            [{"presets": ["push_in", "rain"], "mode": "inside", "region_ids": ["region_1", "region_2"]}],
            [{"presets": ["push_in", "pull_out"], "mode": "full_frame"}],
            [{"presets": ["rain", "cold_tint"], "mode": "behind", "region_id": "region_1"}],
            [{"presets": ["rain"] * (effect_enhancement.MAX_LAYERS + 1), "mode": "full_frame"}],
        ):
            with self.assertRaises(H3Error):
                effect_enhancement.check_stack(bad, regions)

        shots_input = [
            {
                "shot_id": "shot_1",
                "effects": [],
                "regions": [{"id": "region_1"}, {"id": "region_2"}],
            },
            {
                "shot_id": "shot_2",
                "effects": [
                    {"preset": "rain", "mode": "inside", "region_ids": ["region_1", "region_2"]},
                    {"preset": "cold_tint", "mode": "inside", "region_ids": ["region_1", "region_2"]},
                ],
                "regions": [{"id": "region_1"}, {"id": "region_2"}],
            },
        ]
        reply_json = json.dumps({
            "revision": "rev-1",
            "shots": [
                {
                    "shot_id": "shot_1",
                    "action": "replace",
                    "effects": [{"presets": ["rain", "cold_tint"], "mode": "inside", "region_ids": ["region_1", "region_2"]}],
                },
                {
                    "shot_id": "shot_2",
                    "action": "replace",
                    "effects": [{"presets": ["rain", "cold_tint"], "mode": "inside", "region_ids": ["region_1", "region_2"]}],
                },
            ],
        })
        self.assertEqual(
            effect_enhancement.check_reply(reply_json, shots_input, "rev-1"),
            [
                {
                    "shot_id": "shot_1",
                    "action": "replace",
                    "effects": [
                        {"preset": "rain", "mode": "inside", "region_ids": ["region_1", "region_2"]},
                        {"preset": "cold_tint", "mode": "inside", "region_ids": ["region_1", "region_2"]},
                    ],
                },
                {"shot_id": "shot_2", "action": "keep"},
            ],
        )

        self.runtime.script_dir = Path.cwd()
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        list(self.fake_export(self.mix.name, "qwen", "ink wash", 2, True, "landscape", '"all"'))
        folder = visuals.stills_dir(self.mix, self.runtime.output_dir)
        project = self.project()["video"]
        labels_by_key = {s["key"]: s for s in project["plan"]["subjects"]}
        row0 = project["plan"]["rows"][0]
        manifest = effect_regions.manifest_path(folder, row0["image_file"], effect_regions.concepts(row0, labels_by_key))
        manifest.parent.mkdir(exist_ok=True)
        mask1 = f"{row0['image_file']}.{'a' * 32}.region_1.png"
        mask2 = f"{row0['image_file']}.{'b' * 32}.region_2.png"
        for mask in (mask1, mask2):
            Image.new("RGBA", (64, 36), (255, 255, 255, 200)).save(manifest.parent / mask)
        manifest.write_text(json.dumps([
            {"id": "region_1", "label": "window", "mask": mask1, "box": [0, 0, 0.4, 1]},
            {"id": "region_2", "label": "lamp", "mask": mask2, "box": [0.6, 0, 1, 1]},
        ]), encoding="utf-8")

        shot0 = self.project()["video"]["effect_enhancement"]["shots"][0]
        saved = self.ok(self.client.post(
            f"{API}/project/video/effects/shot",
            params=NAME,
            json={
                "shot_id": shot0["shot_id"],
                "image": shot0["image"],
                "effects": [
                    {"preset": "rain", "mode": "inside", "region_ids": ["region_1", "region_2"]},
                    {"preset": "push_in", "mode": "full_frame"},
                ],
            },
        ))["video"]
        layer0 = saved["stills"]["shots"][0]["effect_layers"][0]
        self.assertEqual(layer0["mask_files"], [mask1, mask2])
        self.assertEqual(len(layer0["mask_urls"]), 2)
        for url in layer0["mask_urls"]:
            self.assertEqual(self.client.get(url).status_code, 200)

        data, _ = self.store.soundstage_project("Night Market")
        items = effects_pass.inventory(self.mix, self.runtime.output_dir, project["plan"]["rows"], project["plan"]["subjects"], data)
        self.assertEqual(items[0]["applied"], [
            {"preset": "rain", "mode": "inside", "region_ids": ["region_1", "region_2"]},
            {"preset": "push_in", "mode": "full_frame"},
        ])
        manifest.write_text(json.dumps([{"id": "region_1", "label": "window", "mask": mask1, "box": [0, 0, 0.4, 1]}]), encoding="utf-8")
        invalidated = effects_pass.inventory(self.mix, self.runtime.output_dir, project["plan"]["rows"], project["plan"]["subjects"], data)
        self.assertIsNone(invalidated[0]["applied"])

        corrupt_data = {
            **data,
            "video_effect_stacks": {
                shot0["shot_id"]: {"image": shot0["image"], "effects": [{"preset": "rain", "mode": "inside", "region_ids": []}]},
            },
        }
        empty_regions = effects_pass.inventory(
            self.mix, self.runtime.output_dir, project["plan"]["rows"], project["plan"]["subjects"], corrupt_data,
        )
        self.assertIsNone(empty_regions[0]["applied"])

    def test_add_effect_region_with_points(self):
        from PIL import Image, ImageDraw
        from h3_ui.soundstage import effect_regions

        self.runtime.script_dir = Path.cwd()
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        list(self.fake_export(self.mix.name, "qwen", "ink wash", 2, True, "landscape", '"all"'))
        folder = visuals.stills_dir(self.mix, self.runtime.output_dir)
        project = self.project()["video"]
        shot0 = project["effect_enhancement"]["shots"][0]
        shot1 = project["effect_enhancement"]["shots"][1]

        def call(action, body=None):
            return self.client.post(f"{API}/project/video/effects/{action}", params=NAME, json=body or {})

        # Unsegmented shots cannot add custom segments yet.
        self.assertEqual(
            call("region", {"shot_id": shot0["shot_id"], "image": shot0["image"], "include": [[0.5, 0.5]]}).status_code,
            400,
        )

        # Auto-segment: shot 0 gets no detected regions; shot 1 gets one window region.
        def auto_segment(path, labels, _services, _runtime):
            manifest = effect_regions.manifest_path(folder, path.name, labels)
            manifest.parent.mkdir(exist_ok=True)
            if path.name == shot0["image"]:
                manifest.write_text("[]", encoding="utf-8")
                return []
            mask = f"{path.name}.{'a' * 32}.region_1.png"
            Image.new("RGBA", (64, 36), (255, 255, 255, 200)).save(manifest.parent / mask)
            regions = [{"id": "region_1", "label": "window", "mask": mask, "box": [0, 0, 0.5, 1]}]
            manifest.write_text(json.dumps(regions), encoding="utf-8")
            return regions

        self.export.deps.generation_services = lambda: None
        with patch.object(effect_regions, "prepare"), patch.object(effect_regions, "segment", side_effect=auto_segment):
            self.ok(call("segment"))
            self.assertIsNone(self.wait()["error"])

        # Validation failures.
        self.assertEqual(
            call("region", {"shot_id": shot0["shot_id"], "image": shot0["image"], "include": []}).status_code,
            400,
        )
        self.assertEqual(
            call("region", {"shot_id": shot0["shot_id"], "image": shot0["image"], "include": [[1.2, 0.5]]}).status_code,
            400,
        )
        self.assertEqual(
            call("region", {"shot_id": shot0["shot_id"], "image": shot0["image"],
                            "label": 123, "include": [[0.5, 0.5]]}).status_code,
            400,
        )

        # Non-GPU server rejects point-based segment creation.
        no_gpu_app = FastAPI()
        install_owner_cookie(no_gpu_app, self.store)
        no_gpu_handlers = SoundstageHandlers(SoundstageServices(lambda: self.runtime, None, None, None))
        install_soundstage_page(no_gpu_app, SoundstageActions.of(no_gpu_handlers, interrupt=None), store=self.store,
                                output_dir=self.runtime.output_dir, takes_dir=lambda: self.root / "takes",
                                runtime_config=lambda: self.runtime, gpu=False, video_export=self.export)
        no_gpu_client = TestClient(no_gpu_app)
        self.assertEqual(
            no_gpu_client.post(
                f"{API}/project/video/effects/region", params=NAME,
                json={"shot_id": shot0["shot_id"], "image": shot0["image"], "include": [[0.5, 0.5]]},
            ).status_code,
            400,
        )

        # Add a custom segment with include/exclude points on shot 0 (0 auto-detected regions).
        calls = []

        def click_segment(path, labels, _services, _runtime, *, clicks=None):
            calls.append((labels, clicks))
            mask_dir = folder / effect_regions.MASK_FOLDER
            mask_dir.mkdir(exist_ok=True)
            mask = f"{path.name}.{uuid.uuid4().hex}.region_1.png"
            img = Image.new("RGBA", (64, 36), (0, 0, 0, 0))
            box = (16, 9, 47, 26) if len(calls) == 1 else (0, 0, 15, 17)
            ImageDraw.Draw(img).rectangle(box, fill=(255, 255, 255, 255))
            img.save(mask_dir / mask)
            return [{"id": "region_1", "label": labels[0], "mask": mask,
                     "box": [round(n / d, 4) for n, d in zip(box, (64, 36, 64, 36))]}]

        with patch.object(effect_regions, "prepare"), patch.object(effect_regions, "segment", side_effect=click_segment):
            self.ok(call("region", {
                "shot_id": shot0["shot_id"], "image": shot0["image"],
                "label": "  lantern  ", "include": [[0.5, 0.5]], "exclude": [[0.1, 0.1]],
            }))
            self.assertIsNone(self.wait()["error"])
            self.ok(call("region", {
                "shot_id": shot0["shot_id"], "image": shot0["image"],
                "label": "", "include": [[0.2, 0.2]], "exclude": [],
            }))
            self.assertIsNone(self.wait()["error"])

        self.assertEqual(calls[0], (["lantern"], {"include": [{"x": 32, "y": 18}], "exclude": [{"x": 6, "y": 3}]}))
        self.assertEqual(calls[1], (["segment"], {"include": [{"x": 12, "y": 7}], "exclude": []}))

        regions = self.project()["video"]["effect_enhancement"]["shots"][0]["regions"]
        self.assertEqual([r["id"] for r in regions], ["custom_1", "custom_2"])
        self.assertEqual([r["label"] for r in regions], ["lantern", "segment 2"])
        self.assertEqual(regions[0]["position"], "middle center")
        for region in regions:
            self.assertEqual(self.client.get(region["url"]).status_code, 200)

        # Custom segments work in manual effect stacks and in enhancement prompts.
        saved = self.ok(call("shot", {
            "shot_id": shot0["shot_id"], "image": shot0["image"],
            "effects": [{"preset": "rain", "mode": "inside", "region_id": "custom_1"}],
        }))["video"]
        self.assertEqual(self.client.get(saved["stills"]["shots"][0]["effect_layers"][0]["mask_url"]).status_code, 200)
        prompt_payload = json.loads(self.ok(call("prompt", {"include_manual": True}))["prompt"].split("\n\n")[-1])
        self.assertEqual([s["shot_id"] for s in prompt_payload["shots"]], [shot0["shot_id"], shot1["shot_id"]])
        self.assertEqual([r["id"] for r in prompt_payload["shots"][0]["regions"]], ["custom_1", "custom_2"])

        # Custom segments can also be refined afterwards while keeping their ID, label, and sibling regions.
        with patch.object(effect_regions, "prepare"), patch.object(effect_regions, "segment", side_effect=click_segment):
            self.ok(call("refine", {
                "shot_id": shot0["shot_id"], "image": shot0["image"],
                "region_id": "custom_1", "include": [[0.25, 0.25]], "exclude": [],
            }))
            self.assertIsNone(self.wait()["error"])

        after_refine = self.project()["video"]["effect_enhancement"]["shots"][0]["regions"]
        self.assertEqual([(r["id"], r["label"]) for r in after_refine], [("custom_1", "lantern"), ("custom_2", "segment 2")])
        self.assertNotEqual(after_refine[0]["url"], regions[0]["url"])
        self.assertEqual(after_refine[1]["url"], regions[1]["url"])
        self.assertEqual(self.client.get(after_refine[0]["url"]).status_code, 200)

    def _depth_services(self, root):
        from PIL import Image

        def submit(graph, client):
            outputs = {}
            load_count = sum(1 for spec in graph.values() if spec["class_type"] == "LoadImage") or 1
            for node, spec in graph.items():
                if spec["class_type"] in ("H3EstimateDepthPro2", "H3EstimateMoGe3"):
                    prefix = spec["inputs"].get("filename_prefix") or f"h3/soundstage_depth/{client}/depth"
                    out_dir = (root / prefix).parent
                    out_dir.mkdir(parents=True, exist_ok=True)
                    depth_maps = []
                    normal_maps = []
                    for i in range(1, load_count + 1):
                        out_file = out_dir / f"depth_{i:05d}_.png"
                        Image.new("RGB", (64, 36), (120, 40, 0)).save(out_file)
                        meta = {
                            "version": 1, "preset": spec["inputs"].get("preset", "moge3-vitg"),
                            "width": 64, "height": 36, "f_px": 96.0,
                            "inv_min": 0.0, "inv_max": 0.8, "is_metric": True,
                            "z_p10": 1.6, "z_p25": 2.4, "z_p50": 4.2, "z_p75": 8.0, "z_p90": 18.0,
                            "sky_fraction": 0.1, "subject_z": 4.0, "subject_uv": [0.5, 0.45],
                            "rack_start_z": 1.6, "warm_anchor": {"u": 0.5, "v": 0.6, "z": 3.5, "strength": 0.5},
                            "sky_dir": {"u": 0.3, "v": 0.1}, "auto_strength": 0.9,
                        }
                        depth_maps.append({"filename": out_file.name, "meta": meta})
                        if spec["class_type"] == "H3EstimateMoGe3":
                            norm_file = out_dir / f"normal_{i:05d}_.png"
                            Image.new("RGBA", (64, 36), (128, 128, 255, 255)).save(norm_file)
                            normal_maps.append({"filename": norm_file.name, "meta": {"preset": "moge3-vitg", "width": 64, "height": 36}})
                    entry = {"depth_maps": depth_maps}
                    if normal_maps:
                        entry["normal_maps"] = normal_maps
                    outputs[node] = entry
            return {"outputs": outputs}

        return SimpleNamespace(
            models=SimpleNamespace(ensure_model_keys=lambda keys: None),
            media=SimpleNamespace(stage_file=lambda path, *args, **kwargs: Path(path).name),
            execution=SimpleNamespace(
                object_info=lambda: {"H3EstimateDepthPro2": {}, "H3EstimateMoGe3": {}},
                submit_prompt=submit,
                poll_comfy_progress=lambda *args, **kwargs: [],
                wait_for_history=lambda prompt: prompt,
            ),
        )

    def test_depth_model_setting_validation(self):
        boot = self.ok(self.client.get(f"{API}/boot"))["video"]
        self.assertEqual(boot["default_depth_model"], "depthpro2-l")
        self.assertEqual(boot["default_normal_model"], "moge3-vitg")
        self.assertEqual([item["id"] for item in boot["depth_models"]],
                         ["depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h", "moge3-vitg"])
        self.assertEqual([item["id"] for item in boot["normal_models"]],
                         ["off", "moge3-vitg"])
        self.assertEqual(self.project()["video"]["depth_model"], "depthpro2-l")
        self.assertEqual(self.project()["video"]["normal_model"], "moge3-vitg")

        updated = self.ok(self.client.patch(f"{API}/project/video", params=NAME,
                                            json={"video_depth_model": "moge3-vitg"}))["video"]
        self.assertEqual(updated["depth_model"], "moge3-vitg")
        refused = self.client.patch(f"{API}/project/video", params=NAME,
                                    json={"video_depth_model": "invalid-depth"})
        self.assertEqual(refused.status_code, 400)

    def test_generate_all_vfx_overlaps_ready_runners_and_skips_existing_maps(self):
        from threading import Barrier
        from h3_ui.soundstage import effect_depth, effect_normal, effect_regions

        self.runtime.script_dir = Path.cwd()
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME))
        self.assertIsNone(self.wait()["error"])
        self.export.deps.generation_services = lambda: self._depth_services(self.runtime.output_dir)
        overlap = Barrier(2, timeout=5)

        def geometry(folder, depths, normals, *args, **kwargs):
            self.assertEqual(len(depths), 2)
            self.assertEqual(len(normals), 2)
            overlap.wait()
            return 2, 2

        def masks(requests, *args, **kwargs):
            self.assertTrue(kwargs["verify_masks"])
            overlap.wait()
            return [[] for _ in requests]

        url = f"{API}/project/video/effects/generate-all"
        with (
            patch.object(effect_depth, "_h3_serve_depth_ready", return_value=True),
            patch.object(effect_normal, "_h3_serve_normal_ready", return_value=True),
            patch.object(effect_regions, "_h3_serve_sam31_available", return_value=Path("sam")),
            patch.object(effect_regions, "prepare"),
            patch.object(effect_regions, "segment_stills", side_effect=masks) as segment,
            patch.object(effect_depth, "ensure_stills_depth_and_normal", side_effect=geometry) as maps,
        ):
            started = self.ok(self.client.post(url, params=NAME, json={"verify_masks": True}))
            self.assertEqual(started["video_run"]["kind"], "generate_vfx")
            self.assertIsNone(self.wait()["error"])
            maps.assert_called_once()
            segment.assert_called_once()
            overlap = Barrier(1)
            with patch.object(effect_depth, "missing_stills", return_value=[]), patch.object(
                effect_normal, "missing_stills", return_value=[]
            ):
                self.ok(self.client.post(url, params=NAME, json={"verify_masks": True}))
                self.assertIsNone(self.wait()["error"])
                maps.assert_called_once()
                self.assertEqual(segment.call_count, 2)
            maps.side_effect = None
            maps.return_value = (0, 0)
            self.ok(self.client.post(url, params=NAME, json={"verify_masks": True}))
            self.assertIn("Still missing 2 depth maps and 2 normal maps", self.wait()["error"])

    def test_generate_all_vfx_fallback_finishes_geometry_before_sam(self):
        from h3_ui.soundstage import effect_regions

        self.runtime.script_dir = Path.cwd()
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME))
        self.assertIsNone(self.wait()["error"])
        self.export.deps.generation_services = lambda: self._depth_services(self.runtime.output_dir)

        def masks(requests, *args, **kwargs):
            from h3_ui.soundstage import effect_depth, effect_normal
            requests = list(requests)
            folder = requests[0][0].parent
            images = [path.name for path, *_ in requests]
            self.assertFalse(effect_depth.missing_stills(folder, images, settings["depth_model"]))
            self.assertFalse(effect_normal.missing_stills(folder, images, settings["normal_model"]))
            return [[] for _ in requests]

        settings = self.project()["video"]
        with (
            patch.object(effect_regions, "_h3_serve_sam31_available", return_value=None),
            patch.object(effect_regions, "prepare"),
            patch.object(effect_regions, "segment_stills", side_effect=masks) as segment,
        ):
            self.ok(self.client.post(f"{API}/project/video/effects/generate-all", params=NAME))
            self.assertIsNone(self.wait()["error"])
            segment.assert_called_once()
        video = self.project()["video"]
        self.assertEqual((video["depth_missing"], video["normal_missing"]), (0, 0))

    def test_depth_and_normal_are_on_demand_not_auto_generated(self):
        from PIL import Image
        from h3_ui.soundstage import effect_depth, effect_regions, effects_pass

        self.runtime.script_dir = Path.cwd()
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        self.export.deps.generation_services = lambda: self._depth_services(self.runtime.output_dir)

        # Drawing stills must NOT auto-generate depth or normal maps.
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME))
        self.assertIsNone(self.wait()["error"])
        video = self.project()["video"]
        self.assertEqual(video["depth_missing"], 2)
        self.assertEqual(video["normal_missing"], 2)
        self.assertNotIn("depth_file", video["stills"]["shots"][0])

        # Save to Media must NOT auto-generate depth or normal maps.
        folder = visuals.stills_dir(self.mix, self.runtime.output_dir)
        captured_scenes = []

        def fake_render_stills(audio, root, *, subtitles=0, scene=None, progress=None, **options):
            captured_scenes.append(scene)
            out = folder / "out.mp4"
            out.write_bytes(b"mp4")
            return out

        self.ok(self.client.patch(f"{API}/project/video/shot", params=NAME, json={"index": 0, "effects": ["push_in", "fog"]}))
        with patch.object(visuals, "render_stills", side_effect=fake_render_stills):
            self.ok(self.client.post(f"{API}/project/video/save", params=NAME, json={}))
            self.assertIsNone(self.wait()["error"])
        self.assertEqual(len(captured_scenes), 1)
        self.assertNotIn("depth_file", captured_scenes[0].shots[0])

        # SAM segmentation must NOT auto-generate depth or normal maps.
        def fake_segment(path, labels, _services, _runtime):
            manifest = effect_regions.manifest_path(folder, path.name, labels)
            manifest.parent.mkdir(exist_ok=True)
            mask = f"{path.name}.{'c' * 32}.region_1.png"
            Image.new("RGBA", (64, 36), (255, 255, 255, 255)).save(manifest.parent / mask)
            regions = [{"id": "region_1", "label": "person", "mask": mask, "box": [0.1, 0.2, 0.3, 0.9]}]
            manifest.write_text(json.dumps(regions), encoding="utf-8")
            return regions

        with patch.object(effect_regions, "prepare"), patch.object(effect_regions, "segment", side_effect=fake_segment):
            self.ok(self.client.post(f"{API}/project/video/effects/segment", params=NAME))
            self.assertIsNone(self.wait()["error"])
        self.assertEqual(self.project()["video"]["depth_missing"], 2)

        # Explicit on-demand generation via POST /project/video/depth generates Depth Pro 2 depth,
        # and POST /project/video/normal generates MoGe-3 surface normals independently.
        self.ok(self.client.post(f"{API}/project/video/depth", params=NAME, json={}))
        self.assertIsNone(self.wait()["error"])
        self.assertEqual(self.project()["video"]["depth_missing"], 0)
        self.assertEqual(self.project()["video"]["normal_missing"], 2)

        self.ok(self.client.post(f"{API}/project/video/normal", params=NAME, json={}))
        self.assertIsNone(self.wait()["error"])
        self.assertEqual(self.project()["video"]["normal_missing"], 0)

        refreshed = self.project()["video"]
        shot0 = refreshed["stills"]["shots"][0]
        self.assertIn("depth_file", shot0)
        self.assertIn("depth_meta", shot0)
        self.assertIn("normal_file", shot0)
        self.assertEqual(shot0["depth_meta"]["depth_strength"], 0.9)
        self.assertEqual(self.client.get(shot0["depth_url"]).status_code, 200)
        self.assertEqual(
            self.client.get(f"{API}/video/effect-depth", params={"name": "Night Market", "file": "../bad.png"}).status_code,
            404,
        )
        rev_before = refreshed["effects_revision"]
        # Person SAM region refines subject_z and subject_uv on depth_meta and adds depth_m to prompt_input.
        self.assertLess(shot0["depth_meta"]["subject_z"], 3.5)
        self.assertEqual(shot0["depth_meta"]["subject_uv"], [0.2, 0.55])

        data, _ = self.store.soundstage_project("Night Market")
        rows = refreshed["plan"]["rows"]
        subjects = refreshed["plan"]["subjects"]
        items = effects_pass.inventory(self.mix, self.runtime.output_dir, rows, subjects, data, depth_model="depthpro2-l")
        prompt_shots, _ = effects_pass.prompt_input(items, [])
        self.assertIn("depth_summary", prompt_shots[0])
        self.assertIn("depth_m", prompt_shots[0]["regions"][0])
        self.assertIn("depth_band", prompt_shots[0]["regions"][0])
        shot_input, _ = effects_pass.shot_prompt_input(items, [], items[0]["shot_id"])
        self.assertIn("depth_summary", shot_input)
        self.assertIn("depth_m", shot_input["regions"][0])
        self.assertIn("depth_band", shot_input["regions"][0])

        # Changing depth artifact updates EffectScene revision.
        depth_dir = folder / effect_depth.DEPTH_FOLDER
        for item in depth_dir.glob("*.depth.json"):
            payload = json.loads(item.read_text(encoding="utf-8"))
            payload["rack_start_z"] = 9.5
            payload["z_p90"] = 29.0
            item.write_text(json.dumps(payload), encoding="utf-8")
        self.assertNotEqual(self.project()["video"]["effects_revision"], rev_before)

    def test_depth_shots_do_not_expose_legacy_lama_background_url(self):
        self.runtime.script_dir = Path.cwd()
        self.export.deps.generation_services = lambda: self._depth_services(self.runtime.output_dir)
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        for action in ("draw", "depth"):
            self.ok(self.client.post(f"{API}/project/video/{action}", params=NAME))
            self.assertIsNone(self.wait()["error"])
        shots = self.project()["video"]["stills"]["shots"]
        self.assertTrue(all(s.get("depth_url") for s in shots))
        self.assertTrue(all("background_url" not in s for s in shots))
        self.assertTrue(all("background_status" not in s for s in shots))

    def test_generate_missing_depth_endpoint_and_model_switch(self):
        self.runtime.script_dir = Path.cwd()
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))

        # Draw without depth services (simulating a historical project drawn before depth existed).
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME))
        self.assertIsNone(self.wait()["error"])
        self.assertEqual(self.project()["video"]["depth_missing"], 2)

        # Enable GPU depth services and backfill missing depth via POST /project/video/depth.
        self.export.deps.generation_services = lambda: self._depth_services(self.runtime.output_dir)
        started = self.ok(self.client.post(f"{API}/project/video/depth", params=NAME))
        self.assertEqual(started["video_run"]["kind"], "depth")
        finished = self.wait()
        self.assertIsNone(finished["error"])
        self.assertEqual(finished["status"], "Depth maps ready (2).")
        self.assertEqual(self.project()["video"]["depth_missing"], 0)
        self.assertEqual(self.project()["video"]["normal_missing"], 2)

        # Calling again when nothing is missing returns immediately with a message.
        noop = self.ok(self.client.post(f"{API}/project/video/depth", params=NAME))
        self.assertIn("already has depth", noop["message"])

        # Switching Depth model to moge3-vitg runs joint depth & normals for the new model.
        switched = self.ok(self.client.patch(f"{API}/project/video", params=NAME,
                                             json={"video_depth_model": "moge3-vitg"}))["video"]
        self.assertEqual(switched["depth_model"], "moge3-vitg")
        self.assertEqual(switched["depth_missing"], 2)

        self.ok(self.client.post(f"{API}/project/video/depth", params=NAME))
        finished_moge = self.wait()
        self.assertIsNone(finished_moge["error"])
        self.assertEqual(finished_moge["status"], "Depth & normal maps ready (2).")
        self.assertEqual(self.project()["video"]["depth_missing"], 0)
        self.assertEqual(self.project()["video"]["normal_missing"], 0)

    def test_sam_regions_refine_warm_and_sky_anchors_and_emit_dialogue_focus_cues(self):
        from h3_ui.soundstage import page_video

        meta = {
            "subject_z": 4.0,
            "subject_uv": [0.5, 0.5],
            "sky_fraction": 0.02,
            "warm_anchor": {"u": 0.5, "v": 0.6, "z": 4.0, "strength": 0.4},
            "sky_dir": {"u": 0.5, "v": 0.1},
        }
        enhanced = {
            "regions": [
                {"id": "p_near", "label": "person", "depth_m": 1.8, "box": [0.08, 0.2, 0.36, 0.92]},
                {"id": "p_far", "label": "person", "depth_m": 5.4, "box": [0.62, 0.24, 0.88, 0.88]},
                {"id": "r_lamp", "label": "lamp", "depth_m": 2.6, "box": [0.44, 0.30, 0.56, 0.50]},
                {"id": "r_win", "label": "window", "depth_m": 9.0, "box": [0.70, 0.06, 0.94, 0.42]},
            ]
        }
        enhanced["person_labels"] = ["person", "woman in a navy coat"]
        enhanced["regions"][0]["label"] = "woman in a navy coat"
        refined = page_video._refine_subject_meta(meta, enhanced)
        self.assertEqual(refined["subject_z"], 1.8)
        self.assertEqual(refined["warm_anchor"], {"u": 0.5, "v": 0.4, "z": 2.6, "strength": 0.9})
        self.assertEqual(refined["sky_dir"]["u"], 0.82)
        self.assertLess(refined["sky_dir"]["v"], 0.22)

        timeline = {
            "speakers": [
                {"name": "Mia", "pan": -0.35},
                {"name": "Leo", "pan": 0.35},
            ],
            "lines": [
                {"speaker": "Mia", "start": 0.1, "end": 1.8},
                {"speaker": "Leo", "start": 2.1, "end": 4.2},
                {"speaker": "Mia", "start": 4.5, "end": 5.8},
            ],
        }
        cues = page_video._shot_focus_cues({"start": 0.0, "end": 6.5}, enhanced, timeline)
        self.assertEqual(
            cues,
            [
                {"time": 0.0, "z": 1.8, "uv": [0.22, 0.56]},
                {"time": 2.1, "z": 5.4, "uv": [0.75, 0.56]},
                {"time": 4.5, "z": 1.8, "uv": [0.22, 0.56]},
            ],
        )

        enhanced["regions"].append({"id": "p_third", "label": "person", "depth_m": 8.0, "box": [0, 0, 1, 1]})
        timeline["lines"][-1]["speaker"] = "Unpanned"
        cues = page_video._shot_focus_cues({"start": 0.0, "end": 6.5}, enhanced, timeline)
        self.assertEqual([cue["z"] for cue in cues], [1.8, 5.4, 8.0])

    def test_single_shot_effect_enhancement_sends_visual_inputs_and_adds_new_segments(self):
        from PIL import Image, ImageDraw
        from h3_app.soundstage import effect_enhancement
        from h3_app.errors import H3Error
        from h3_ui.soundstage import effect_regions

        self.runtime.script_dir = Path.cwd()
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        list(self.fake_export(self.mix.name, "qwen", "ink wash", 2, True, "landscape", '"all"'))
        folder = visuals.stills_dir(self.mix, self.runtime.output_dir)
        self.export.deps.generation_services = lambda: self._depth_services(self.runtime.output_dir)

        # Depth is on demand. Supply it before testing the three visual attachments.
        self.ok(self.client.post(f"{API}/project/video/depth", params=NAME, json={}))
        self.assertIsNone(self.wait()["error"])
        shot0_init = self.project()["video"]["effect_enhancement"]["shots"][0]
        shot1_init = self.project()["video"]["effect_enhancement"]["shots"][1]
        self.assertFalse(shot0_init["segmented"])

        def call(action, body=None):
            return self.client.post(f"{API}/project/video/effects/{action}", params=NAME, json=body or {})

        auto_segmented = []

        def fake_auto_segment(path, labels, _services, _runtime):
            auto_segmented.append(path.name)
            manifest = effect_regions.manifest_path(folder, path.name, labels)
            manifest.parent.mkdir(exist_ok=True)
            mask = f"{path.name}.{'d' * 32}.region_1.png"
            img = Image.new("RGBA", (64, 36), (0, 0, 0, 0))
            ImageDraw.Draw(img).rectangle((0, 4, 24, 34), fill=(255, 255, 255, 255))
            img.save(manifest.parent / mask)
            regions = [{"id": "region_1", "label": "person", "mask": mask, "box": [0.0, 0.1111, 0.375, 0.9444]}]
            manifest.write_text(json.dumps(regions), encoding="utf-8")
            return regions

        new_seg_calls = []

        def fake_segment_new_regions(path, requests, existing_regions, _services, _runtime, *, max_total=24):
            new_seg_calls.append((path.name, requests, [r["id"] for r in existing_regions or ()], max_total))
            mask_dir = folder / effect_regions.MASK_FOLDER
            mask_dir.mkdir(exist_ok=True)
            mask = f"{path.name}.{'e' * 32}.region_1.png"
            img = Image.new("RGBA", (64, 36), (0, 0, 0, 0))
            ImageDraw.Draw(img).rectangle((42, 10, 58, 28), fill=(255, 255, 255, 255))
            img.save(mask_dir / mask)
            created = {
                "custom_1": {
                    "id": "custom_1",
                    "label": requests[0]["label"],
                    "mask": mask,
                    "box": [0.6562, 0.2778, 0.9062, 0.7778],
                }
            }
            return created, {requests[0]["id"]: "custom_1"}, ["missing smoke"]

        captured_media = []
        captured_request = {}

        def fake_write_prompt(**kwargs):
            for label, media_path in kwargs["media_values"]:
                p = Path(media_path)
                self.assertTrue(p.is_file(), f"Missing visual attachment {p}")
                captured_media.append((label, p.suffix, p.stat().st_size))
            req = json.loads(kwargs["request_text"])
            captured_request.update(req)
            reply_obj = {
                "revision": req["revision"],
                "shot_id": req["shot"]["shot_id"],
                "action": "replace",
                "summary": "Added mist behind Mia and warm flicker inside the stall lantern.",
                "new_regions": [
                    {
                        "id": "new_1",
                        "label": "stall lantern",
                        "prompt": "paper lantern",
                        "box": [0.65, 0.25, 0.92, 0.80],
                        "include": [[0.76, 0.38], [0.80, 0.66]],
                    },
                    {
                        "id": "new_unused",
                        "label": "unused crate",
                        "prompt": "wooden crate",
                        "include": [[0.10, 0.82], [0.16, 0.92]],
                    },
                ],
                "effects": [
                    {"presets": ["push_in", "rain"], "mode": "full_frame", "intensity": 0.6},
                    {"preset": "fog", "mode": "behind", "region_id": "region_1", "intensity": 0.55, "feather": 6},
                    {"presets": ["warm_glow", "flicker"], "mode": "inside", "region_id": "new_1", "intensity": 0.75, "feather": 5},
                ],
            }
            return json.dumps(reply_obj), "OK"

        with (
            patch.object(effect_regions, "prepare"),
            patch.object(effect_regions, "segment", side_effect=fake_auto_segment),
            patch.object(effect_regions, "segment_new_regions", side_effect=fake_segment_new_regions),
            patch("h3_app.soundstage.effect_enhancement.write_prompt", side_effect=fake_write_prompt),
        ):
            self.ok(call("shot/generate", {
                "shot_id": shot0_init["shot_id"],
                "image": shot0_init["image"],
                "draft_effects": [{"preset": "rain", "mode": "full_frame"}],
                "direction": "  mist behind Mia and warm glow on the lantern ",
                "writer": {"openai_model": "vision-pro", "prompt_writer_backend": "OpenAI-compatible"},
            }))
            self.assertIsNone(self.wait()["error"])

        # Only shot 0 was auto-segmented; shot 1 remained unsegmented!
        self.assertEqual(auto_segmented, [shot0_init["image"]])
        # Both <Shot Image>, <Depth Map>, and <Segmented Regions Overlay> were attached!
        self.assertEqual(len(captured_media), 3)
        self.assertTrue(captured_media[0][0].startswith("<Shot Image>"))
        self.assertTrue(captured_media[1][0].startswith("<Depth Map>"))
        self.assertTrue(captured_media[2][0].startswith("<Segmented Regions Overlay>"))
        self.assertTrue(all(size > 0 for _, _, size in captured_media))

        # Request included rich single-shot context, depth_summary, neighbors, and user_direction.
        self.assertEqual(captured_request["user_direction"], "mist behind Mia and warm glow on the lantern")
        self.assertTrue(captured_request["can_add_regions"])
        self.assertIn("depth_summary", captured_request["shot"])
        self.assertIn("next_shot", captured_request["shot"]["neighbors"])
        self.assertEqual(captured_request["shot"]["effects"], [{"preset": "rain", "mode": "full_frame"}])

        # Unused new_regions ("new_unused") were pruned before calling SAM 3.1!
        self.assertEqual(len(new_seg_calls), 1)
        self.assertEqual([r["id"] for r in new_seg_calls[0][1]], ["new_1"])

        after = self.project()["video"]["effect_enhancement"]
        shot0 = after["shots"][0]
        shot1 = after["shots"][1]
        self.assertTrue(shot0["segmented"])
        self.assertFalse(shot1["segmented"])
        self.assertEqual([r["id"] for r in shot0["regions"]], ["region_1", "custom_1"])
        self.assertEqual(shot0["regions"][1]["label"], "stall lantern")
        self.assertIn("depth_m", shot0["regions"][1])
        self.assertEqual(self.client.get(shot0["regions"][1]["url"]).status_code, 200)

        proposal = shot0["proposal"]
        self.assertIsNotNone(proposal)
        self.assertEqual(proposal["action"], "replace")
        self.assertEqual(proposal["added_regions"], ["custom_1"])
        self.assertIn("stall lantern", proposal["summary"])
        self.assertEqual(proposal["effects"][-1], {
            "preset": "flicker",
            "mode": "inside",
            "region_id": "custom_1",
            "intensity": 0.75,
            "feather": 5,
        })
        self.assertEqual(self.client.get(proposal["layers"][-1]["mask_url"]).status_code, 200)

        # Test Copy shot prompt and Pasted shot reply (and dismissing / saving).
        copied = self.ok(call("shot/prompt", {
            "shot_id": shot0["shot_id"],
            "image": shot0["image"],
            "direction": "keep simple",
        }))["prompt"]
        copied_req = json.loads(copied.split("\n\n")[-1])
        self.assertEqual(copied_req["shot"]["shot_id"], shot0["shot_id"])
        pasted_reply = json.dumps({
            "revision": copied_req["revision"],
            "shot_id": shot0["shot_id"],
            "action": "replace",
            "summary": "Focused rain inside the stall lantern.",
            "effects": [{"preset": "rain", "mode": "inside", "region_id": "custom_1", "intensity": 0.5}],
        })
        pasted_state = self.ok(call("shot/reply", {
            "shot_id": shot0["shot_id"],
            "image": shot0["image"],
            "direction": "keep simple",
            "reply": pasted_reply,
        }))["video"]["effect_enhancement"]["shots"][0]
        self.assertEqual(pasted_state["proposal"]["effects"], [
            {"preset": "rain", "mode": "inside", "region_id": "custom_1", "intensity": 0.5}
        ])

        # Dismissing proposal clears shot0["proposal"] without touching saved stack.
        dismissed = self.ok(call("shot", {
            "shot_id": shot0["shot_id"],
            "image": shot0["image"],
            "dismiss_proposal": True,
        }))["video"]["effect_enhancement"]["shots"][0]
        self.assertIsNone(dismissed["proposal"])

        # Non-ASCII prompt with >=2 distinct points degrades cleanly to multi-point segmentation instead of failing.
        cleaned_new = effect_enhancement.check_new_regions(
            [{"id": "new_1", "label": "灯笼", "prompt": "纸灯笼", "box": [0.2, 0.2, 0.5, 0.6], "include": [[0.30, 0.32], [0.40, 0.50]]}],
            {"region_1"},
        )
        self.assertEqual(cleaned_new[0]["prompt"], "")
        self.assertEqual(len(cleaned_new[0]["include"]), 2)
        # Fewer than 2 distinct include points are rejected so SAM never gets a single subpart point.
        with self.assertRaises(H3Error):
            effect_enhancement.check_new_regions(
                [{"id": "new_1", "label": "lantern", "prompt": "paper lantern", "include": [[0.35, 0.40]]}],
                {"region_1"},
            )
        with self.assertRaises(H3Error):
            effect_enhancement.check_new_regions(
                [{"id": "new_1", "label": "lantern", "prompt": "paper lantern", "include": [[0.35, 0.40], [0.35, 0.40]]}],
                {"region_1"},
            )

    def test_single_shot_effect_enhancement_works_on_cpu_workshop_without_gpu(self):
        import os
        from unittest.mock import Mock
        import h3_gpu
        from h3_app.errors import H3Error
        from h3_ui.soundstage import effect_regions

        self.runtime.script_dir = Path.cwd()
        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        list(self.fake_export(self.mix.name, "qwen", "ink wash", 2, True, "landscape", '"all"'))
        self.export.deps.generation_services = Mock(side_effect=H3Error(h3_gpu.CPU_ONLY_MESSAGE))

        shot0 = self.project()["video"]["effect_enhancement"]["shots"][0]
        captured = {}

        def fake_write_prompt(**kwargs):
            captured["media_labels"] = [label for label, _ in kwargs["media_values"]]
            req = json.loads(kwargs["request_text"])
            captured["can_add_regions"] = req["can_add_regions"]
            return json.dumps({
                "revision": req["revision"],
                "shot_id": req["shot"]["shot_id"],
                "action": "replace",
                "summary": "Added atmospheric rain and gentle push-in.",
                "new_regions": [
                    {"id": "new_1", "label": "lantern", "prompt": "paper lantern", "include": [[0.46, 0.42], [0.54, 0.58]]}
                ],
                "effects": [
                    {"presets": ["push_in", "rain"], "mode": "full_frame", "intensity": 0.6},
                    {"preset": "warm_glow", "mode": "inside", "region_id": "new_1", "intensity": 0.7},
                ],
            }), "OK"

        # 1. Under H3_CPU_ONLY=1, /boot reports gpu=False, SAM/Depth GPU calls are skipped completely,
        #    and single-shot enhancement succeeds with <Shot Image> and drops unmaterialized new_regions cleanly.
        with (
            patch.dict(os.environ, {h3_gpu.CPU_ONLY_ENV: "1"}),
            patch.object(effect_regions, "prepare", side_effect=AssertionError("SAM called on CPU Workshop")),
            patch("h3_app.soundstage.effect_enhancement.write_prompt", side_effect=fake_write_prompt),
        ):
            boot = self.ok(self.client.get(f"{API}/boot"))
            self.assertFalse(boot["gpu"])
            self.ok(self.client.post(f"{API}/project/video/effects/shot/generate", params=NAME, json={
                "shot_id": shot0["shot_id"],
                "image": shot0["image"],
            }))
            self.assertIsNone(self.wait()["error"])

        enhanced = self.project()["video"]["effect_enhancement"]["shots"][0]
        self.assertEqual(len(captured["media_labels"]), 1)
        self.assertTrue(captured["media_labels"][0].startswith("<Shot Image>"))
        self.assertFalse(captured["can_add_regions"])
        self.assertIsNotNone(enhanced["proposal"])
        self.assertEqual(enhanced["proposal"]["effects"], [
            {"preset": "push_in", "mode": "full_frame"},
            {"preset": "rain", "mode": "full_frame", "intensity": 0.6},
        ])
        self.assertTrue(any("GPU segmentation is unavailable" in w for w in enhanced["proposal"]["warnings"]))

        # 2. Even on a GPU endpoint where ComfyUI raises H3Error during SAM prep/segmentation,
        #    single-shot enhancement degrades gracefully instead of discarding the LLM result.
        with patch("h3_app.soundstage.effect_enhancement.write_prompt", side_effect=fake_write_prompt):
            self.ok(self.client.post(f"{API}/project/video/effects/shot/generate", params=NAME, json={
                "shot_id": shot0["shot_id"],
                "image": shot0["image"],
            }))
            self.assertIsNone(self.wait()["error"])
        fallback = self.project()["video"]["effect_enhancement"]["shots"][0]["proposal"]
        self.assertIsNotNone(fallback)
        self.assertEqual(len(fallback["effects"]), 2)
        self.assertTrue(any("Skipped" in w for w in fallback["warnings"]))

        # 3. CPU-only env also blocks point-based add_effect_region even when gpu=True was passed.
        with patch.dict(os.environ, {h3_gpu.CPU_ONLY_ENV: "1"}):
            resp = self.client.post(
                f"{API}/project/video/effects/region", params=NAME,
                json={"shot_id": shot0["shot_id"], "image": shot0["image"], "include": [[0.5, 0.5]]},
            )
            self.assertEqual(resp.status_code, 400)

        # 4. Automated single-shot enhancement retries once on a validation error and tolerates a
        #    garbled revision echo (server already verifies state before committing).
        attempts = []

        def retry_writer(**kwargs):
            attempts.append(kwargs.get("context"))
            if len(attempts) == 1:
                return ("not valid json", "ok")
            return (json.dumps({
                "revision": "garbled-hash-from-llm",
                "shot_id": shot0["shot_id"],
                "action": "replace",
                "summary": "Added soft fog.",
                "effects": [{"preset": "fog", "mode": "full_frame", "intensity": 0.5}],
            }), "ok")

        with (
            patch.dict(os.environ, {h3_gpu.CPU_ONLY_ENV: "1"}),
            patch("h3_app.soundstage.effect_enhancement.write_prompt", side_effect=retry_writer),
        ):
            self.ok(self.client.post(f"{API}/project/video/effects/shot/generate", params=NAME, json={
                "shot_id": shot0["shot_id"],
                "image": shot0["image"],
            }))
            self.assertIsNone(self.wait()["error"])
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0], "")
        self.assertIn("failed validation", attempts[1])
        retried = self.project()["video"]["effect_enhancement"]["shots"][0]["proposal"]
        self.assertEqual(retried["effects"], [{"preset": "fog", "mode": "full_frame", "intensity": 0.5}])

    def test_layer_anchors_region_centers_and_stills_regions(self):
        from h3_app.soundstage import effect_enhancement
        from h3_app.errors import H3Error
        from h3_ui.soundstage import effects_export, effects_pass, page_video

        regions = {"region_1", "region_2"}
        checked = effect_enhancement.check_stack([
            {"preset": "warm_glow", "mode": "full_frame", "intensity": 0.7, "anchor": [0.25123, 0.625]},
            {"preset": "sunbeams", "mode": "inside", "region_id": "region_1", "anchor": [0.8, 0.12]},
            {"preset": "rain", "mode": "full_frame", "anchor": [0.5, 0.5]},
        ], regions)
        self.assertEqual(checked[0]["anchor"], [0.2512, 0.625])
        self.assertEqual(checked[1]["anchor"], [0.8, 0.12])
        self.assertNotIn("anchor", checked[2])

        for bad_anchor in ([1.2, 0.5], [-0.1, 0.5], [0.5], "center"):
            with self.assertRaises(H3Error):
                effect_enhancement.check_stack(
                    [{"preset": "warm_glow", "mode": "full_frame", "anchor": bad_anchor}],
                    regions,
                )

        item = {
            "regions": [
                {"id": "region_1", "label": "lantern", "mask": "s.a.region_1.png", "box": [0.1, 0.2, 0.3, 0.6], "depth_m": 2.4},
                {"id": "region_2", "label": "window", "mask": "s.b.region_2.png", "box": [0.5, 0.1, 0.9, 0.5], "depth_m": 6.0},
            ],
        }
        payload = effects_pass.layer_payload("demo", item, [
            {"preset": "warm_glow", "mode": "inside", "region_id": "region_1"},
            {"preset": "fog", "mode": "behind", "region_ids": ["region_1", "region_2"]},
            {"preset": "rain", "mode": "inside", "region_id": "region_2"},
        ])
        self.assertEqual(payload[0]["region_box"], [0.1, 0.2, 0.3, 0.6])
        self.assertEqual(payload[0]["region_center"], [0.2, 0.4])
        self.assertEqual(payload[0]["region_depth_m"], 2.4)
        self.assertEqual(payload[0]["region_role"], "light_source")
        self.assertEqual(payload[1]["region_box"], [0.1, 0.1, 0.9, 0.6])
        self.assertEqual(payload[1]["region_center"], [0.5, 0.35])
        self.assertEqual(payload[1]["region_depth_m"], 2.4)
        self.assertEqual(payload[1]["region_role"], "mixed")
        self.assertEqual(payload[2]["region_role"], "opening")

        # Verify dynamic 3D light options (color, light_level, light_motion) and 3D camera focus switching.
        checked_3d = effect_enhancement.check_stack([
            {
                "preset": "dolly_focus",
                "mode": "full_frame",
                "focus_pull": "near_to_far",
                "focus_regions": ["region_1", "region_2"],
            },
            {
                "preset": "light_3d",
                "mode": "full_frame",
                "intensity": 0.82,
                "anchor": [0.22, 0.41],
                "color": "cyan",
                "light_level": "dramatic",
                "light_motion": "sweep",
            },
            {
                "preset": "env_light",
                "mode": "full_frame",
                "intensity": 0.78,
                "anchor": [0.42, 0.08],
                "color": "golden_hour",
                "light_level": "dramatic",
                "light_motion": "day_to_night",
            },
            {
                "preset": "warm_glow",
                "mode": "inside",
                "region_id": "region_1",
                "intensity": 0.65,
                "feather": 8,
                "color": "#ffaa44",
                "light_level": "bright",
                "light_motion": "flicker",
            },
        ], regions)
        self.assertEqual(checked_3d[0]["focus_pull"], "near_to_far")
        self.assertEqual(checked_3d[0]["focus_regions"], ["region_1", "region_2"])
        self.assertEqual(checked_3d[1]["color"], "cyan")
        self.assertEqual(checked_3d[1]["light_level"], "dramatic")
        self.assertEqual(checked_3d[1]["light_motion"], "sweep")
        self.assertEqual(checked_3d[2]["preset"], "env_light")
        self.assertEqual(checked_3d[2]["color"], "golden_hour")
        self.assertEqual(checked_3d[2]["light_motion"], "day_to_night")
        self.assertEqual(checked_3d[3]["color"], "#ffaa44")

        for bad_layer in (
            {"preset": "light_3d", "mode": "full_frame", "color": "ultraviolet_x"},
            {"preset": "light_3d", "mode": "full_frame", "light_level": "extreme"},
            {"preset": "light_3d", "mode": "full_frame", "light_motion": "teleport"},
            {"preset": "look_3d", "mode": "full_frame", "focus_pull": "invalid"},
            {"preset": "look_3d", "mode": "full_frame", "focus_regions": ["region_missing"]},
            {"preset": "look_3d", "mode": "full_frame", "focus_regions": ["region_1", "region_2", "region_3"]},
        ):
            with self.assertRaises(H3Error):
                effect_enhancement.check_stack([bad_layer], regions)

        focus_payload = effects_pass.layer_payload("demo", item, checked_3d)
        self.assertEqual(focus_payload[0]["focus_depths_m"], [2.4, 6.0])
        self.assertEqual(focus_payload[0]["focus_centers"], [[0.2, 0.4], [0.7, 0.3]])

        partial_depth_item = {
            "regions": [
                {"id": "region_1", "label": "lantern", "mask": "s.a.region_1.png", "box": [0.1, 0.2, 0.3, 0.6]},
                {"id": "region_2", "label": "window", "mask": "s.b.region_2.png", "box": [0.5, 0.1, 0.9, 0.5], "depth_m": 6.0},
            ],
        }
        paired_payload = effects_pass.layer_payload("demo", partial_depth_item, [checked_3d[0]])
        self.assertEqual(paired_payload[0]["focus_depths_m"], [6.0])
        self.assertEqual(paired_payload[0]["focus_centers"], [[0.7, 0.3]])

        record = {"revision": "rev1", "fps": 24, "orientation": "landscape",
                  "shots": [{"first_frame": 0, "frames": 48, "image": "shot_1.jpg", "shot_id": "shot_1"}]}
        rows = [{"index": 0, "shot_id": "shot_1", "start": 0.0, "end": 2.0,
                 "image": page_video.still_url("demo", "shot_1.jpg"), "effects": ["fog"]}]
        enhanced = [{"shot_id": "shot_1", "image": "shot_1.jpg", "applied": None, "regions": item["regions"]}]
        stills = page_video.stills_payload("demo", record, rows, enhanced)
        self.assertEqual(len(stills["shots"][0]["regions"]), 2)
        self.assertEqual(stills["shots"][0]["regions"][0]["label"], "lantern")
        self.assertIn("effect-mask", stills["shots"][0]["regions"][0]["url"])

        # Transient regions metadata must not alter EffectScene export revision.
        scene_a = effects_export.EffectScene("rev1", stills["shots"], [])
        no_regions = [{k: v for k, v in stills["shots"][0].items() if k != "regions"}]
        scene_b = effects_export.EffectScene("rev1", no_regions, [])
        self.assertEqual(scene_a.revision, scene_b.revision)

        def masked_revision(url):
            shot = {**no_regions[0], "depth_file": "depth.png",
                    "regions": [{"role": "character", "url": url, "depth_m": 1.5}]}
            return effects_export.EffectScene("rev1", [shot], []).revision

        original = masked_revision("/mask?project=a&file=person.png")
        self.assertEqual(original, masked_revision("/mask?project=b&file=person.png"))
        self.assertNotEqual(original, masked_revision("/mask?project=a&file=refined.png"))

        # Every JS module in h3_ui/soundstage/page must be served by STATIC_TYPES.
        from h3_ui.soundstage import page as soundstage_page

        on_disk_js = {path.name for path in soundstage_page.STATIC.glob("*.js")}
        self.assertTrue(on_disk_js.issubset(soundstage_page.STATIC_TYPES), on_disk_js - set(soundstage_page.STATIC_TYPES))

    def test_unified_layer_contract_orthogonal_impact_shake_new_presets_and_optical_transitions(self):
        from h3_app.soundstage import effect_enhancement, visual_effects, visual_plan, visuals
        from h3_app.errors import H3Error
        from h3_ui.soundstage import page_video

        # Phase 1: orthogonal impact_shake in check_effects, edit_shot, and check_stack
        combo = ["push_in", "impact_shake", "water_reflection", "memory_grade"]
        self.assertEqual(visual_effects.check_effects(combo), combo)
        for invalid in (
            ["push_in", "pan_left"],
            ["impact_shake", "impact_shake"],
            ["push_in", "impact_shake", "rain", "fog"],
        ):
            with self.assertRaises(H3Error):
                visual_effects.check_effects(invalid)

        plan_doc = {
            "shots": [
                {"start": 0, "transition": "cut", "beat": "A", "prompt": "Wet alley", "effects": ["push_in", "impact_shake"]},
                {"start": 2, "transition": "depth_dissolve", "beat": "B", "prompt": "Desert road", "effects": ["heat_haze"]},
                {"start": 4, "transition": "rack_dissolve", "beat": "C", "prompt": "Old memory", "effects": ["memory_grade"]},
                {"start": 6, "transition": "whip_pan", "beat": "D", "prompt": "Sudden turn", "effects": []},
            ]
        }
        swapped = visual_plan.edit_shot(plan_doc, 0, effect_kind="camera", effect="look_3d")
        self.assertEqual(swapped["shots"][0]["effects"], ["look_3d", "impact_shake"])
        cleared = visual_plan.edit_shot(swapped, 0, effect_kind="camera", effect="")
        self.assertEqual(cleared["shots"][0]["effects"], [])

        regions = {"puddle_1", "actor_1"}
        stack_impulse_field = effect_enhancement.check_stack([
            {"preset": "dolly_focus", "mode": "full_frame", "focus_pull": "rack_in", "impulse": "impact_shake"},
            {"preset": "water_reflection", "mode": "inside", "region_id": "puddle_1", "intensity": 0.85, "feather": 6},
            {"preset": "heat_haze", "mode": "behind", "region_id": "actor_1", "intensity": 0.65},
            {"preset": "memory_grade", "mode": "full_frame", "intensity": 0.8, "color": "amber", "light_level": "dramatic"},
        ], regions)
        self.assertEqual(stack_impulse_field[0]["impulse"], "impact_shake")
        self.assertEqual(stack_impulse_field[1]["preset"], "water_reflection")
        self.assertEqual(stack_impulse_field[2]["preset"], "heat_haze")
        self.assertEqual(stack_impulse_field[3]["preset"], "memory_grade")

        stack_pair = effect_enhancement.check_stack([
            {"preset": "push_in", "mode": "full_frame"},
            {"preset": "impact_shake", "mode": "full_frame"},
        ], regions)
        self.assertEqual([l["preset"] for l in stack_pair], ["push_in", "impact_shake"])

        for bad_cam in (
            [{"preset": "push_in", "mode": "full_frame"}, {"preset": "pan_left", "mode": "full_frame"}],
            [{"preset": "push_in", "mode": "full_frame", "impulse": "impact_shake"}, {"preset": "impact_shake", "mode": "full_frame"}],
            [{"preset": "memory_grade", "mode": "behind", "region_id": "actor_1"}],
        ):
            with self.assertRaises(H3Error):
                effect_enhancement.check_stack(bad_cam, regions)

        # Unified layer normalization & alias resolution
        norm_from_strings = effect_enhancement.normalize_effect_layers(["warm_glow", "rack_focus"], resolve_aliases=True)
        self.assertEqual(norm_from_strings[0]["preset"], "light_3d")
        self.assertEqual(norm_from_strings[0]["alias_of"], "warm_glow")
        self.assertEqual(norm_from_strings[0]["color"], "warm")
        self.assertEqual(norm_from_strings[1]["preset"], "dolly_focus")
        self.assertEqual(norm_from_strings[1]["focus_pull"], "rack_in")

        # Phase 5: Depth-Aware & Optical Transitions compile, persist, retime, and activate EffectScene
        compiled = visual_plan.compile_plan(plan_doc, 8.0, "cinematic", 10)
        self.assertEqual([visuals.shot_transition(s) for s in compiled], ["cut", "depth_dissolve", "rack_dissolve", "whip_pan"])
        self.assertEqual([s.dissolve for s in compiled], [False, True, True, True])

        imgs = [self._make_test_png(f"t_{i}.png") for i in range(4)] if hasattr(self, "_make_test_png") else []
        if not imgs:
            from PIL import Image
            for i in range(4):
                p = Path(self.runtime.output_dir) / f"trans_{i}.png"
                Image.new("RGB", (64, 36), (40 + i * 30, 60, 90)).save(p)
                imgs.append(p)
        visuals.keep_stills(self.mix, self.runtime.output_dir, compiled, imgs, {"model": "qwen"}, total_frames=8 * 24)
        rec = visuals.read_stills(self.mix, self.runtime.output_dir)
        self.assertEqual([visuals.still_transition(s) for s in rec["shots"]], ["cut", "depth_dissolve", "rack_dissolve", "whip_pan"])

        # Retime transition without redrawing
        retimed_shots = [*compiled[:3], visuals.Shot(compiled[3].first, compiled[3].frames, True, compiled[3].prompt, compiled[3].beat, transition="depth_dissolve")]
        visuals.retime_stills(self.mix, self.runtime.output_dir, retimed_shots)
        rec2 = visuals.read_stills(self.mix, self.runtime.output_dir)
        self.assertEqual(visuals.still_transition(rec2["shots"][3]), "depth_dissolve")

        stills_out = page_video.stills_payload("demo", rec2, [])
        self.assertEqual([s["transition"] for s in stills_out["shots"]], ["cut", "depth_dissolve", "rack_dissolve", "depth_dissolve"])
        self.assertAlmostEqual(stills_out["shots"][1]["fade"], 16 / 24, places=4)
        # EffectScene activates when optical transitions are present even if shot effects are empty
        only_optical = {"revision": "r_opt", "shots": [{"start": 0.0, "end": 2.0, "fade": 0.0, "transition": "cut", "effects": []},
                                                        {"start": 2.0, "end": 4.0, "fade": 0.4167, "transition": "whip_pan", "effects": []}]}
        self.assertIsNotNone(page_video.effect_scene(only_optical, {"sounds": []}))

    def test_video_style_patch_fast_path_skips_heavy_inventory_and_planning_mix(self):
        from h3_ui.soundstage import effects_pass, page_video, visuals

        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME))
        self.assertIsNone(self.wait()["error"])

        with (
            patch.object(effects_pass, "inventory", side_effect=AssertionError("inventory should not run on style patch")),
            patch.object(page_video, "planning_mix", side_effect=AssertionError("planning_mix should not run on style patch")),
            patch.object(visuals, "preview_images", side_effect=AssertionError("preview_images should not run on style patch")),
        ):
            res = self.ok(self.client.patch(
                f"{API}/project/video",
                params={**NAME, "patch": "1"},
                json={"video_style": STYLE_PRESETS["Pixel art"]},
            ))
        patch_data = res["video_patch"]
        self.assertEqual(patch_data["preset"], "Pixel art")
        self.assertEqual(patch_data["depth_style"], {"flat": True, "parallax_scale": 0.0})
        self.assertEqual(patch_data["row_statuses"], ["changed", "changed"])
        self.assertEqual(patch_data["counts"], {"drawn": 0, "changed": 2, "todo": 0})
        self.assertIn("portrait_current", patch_data)

    def test_server_export_includes_dialogue_avatar_parity_and_invalidation(self):
        from h3_ui.soundstage import effects_export, page_video, visuals

        self.ok(self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        self.ok(self.client.post(f"{API}/project/video/draw", params=NAME))
        self.assertIsNone(self.wait()["error"])
        # Switch to RPG dialogue mode with subtitles enabled, shot VFX disabled, and a bound avatar.
        self.ok(self.client.patch(
            f"{API}/project/video",
            params=NAME,
            json={
                "video_effects_enabled": False,
                "video_subtitles": True,
                "video_subtitle_style": "rpg",
                "video_avatar_size": 110,
                "video_avatar_hold": 6,
                "video_dialogue_opacity": 80,
            },
        ))
        self.ok(self.client.patch(
            f"{API}/project/slot",
            params={**NAME, "kind": "voice", "slot": 0},
            json={"avatar_id": "custom-host-1", "avatar_enabled": True},
        ))
        before_save = self.project()["video"]
        self.assertIsNotNone(before_save["effects_revision"])

        captured_kwargs = {}

        def fake_render(audio, shots, images, output_dir, subtitles=None, size=(1280, 720), **kwargs):
            captured_kwargs["subtitles"] = subtitles
            captured_kwargs.update(kwargs)
            video = Path(output_dir) / f"{Path(audio).stem}_illustrated_rpg.mp4"
            video.write_bytes(b"MP4")
            return video

        with patch.object(visuals, "render_video", side_effect=fake_render), patch.object(visuals, "which"):
            self.ok(self.client.post(f"{API}/project/video/save", params=NAME, json={}))
            self.assertIsNone(self.wait()["error"])

        # RPG dialogue activates browser-stage frame_batches and suppresses duplicate FFmpeg ASS subtitles.
        self.assertIn("frame_batches", captured_kwargs)
        self.assertIsNone(captured_kwargs["subtitles"])
        saved_vid = self.project()["video"]
        self.assertTrue(saved_vid["latest"]["current"])
        self.assertEqual(saved_vid["latest"]["subtitle_style"], "rpg")
        self.assertEqual(saved_vid["latest"]["effects_revision"], before_save["effects_revision"])

        self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_avatar_hold": 0}))
        after_hold = self.project()["video"]
        self.assertNotEqual(after_hold["effects_revision"], before_save["effects_revision"])
        self.assertFalse(after_hold["latest"]["current"])
        self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_avatar_hold": 6}))
        self.assertTrue(self.project()["video"]["latest"]["current"])

        # Changing avatar_size or dialogue_opacity or avatar_id must invalidate effects_revision and latest["current"].
        self.ok(self.client.patch(f"{API}/project/video", params=NAME, json={"video_avatar_size": 125}))
        after_resize = self.project()["video"]
        self.assertNotEqual(after_resize["effects_revision"], before_save["effects_revision"])
        self.assertFalse(after_resize["latest"]["current"])

        # Verify EffectScene.revision ignores bulky avatar_tracks while reacting to speaker avatar changes.
        base_dlg = {
            "subtitles": True,
            "subtitle_style": "rpg",
            "subtitle_size": 100,
            "avatar_size": 100,
            "dialogue_opacity": 88,
            "speakers": [{"slot": 0, "name": "Mia", "avatar": {"avatar_id": "a1", "enabled": True, "flip_x": False}}],
            "lines": [],
        }
        s1 = effects_export.EffectScene("r1", [], [], dialogue={**base_dlg, "avatar_tracks": {"fps": 30}})
        s2 = effects_export.EffectScene("r1", [], [], dialogue={**base_dlg, "avatar_tracks": {"fps": 60}})
        s3 = effects_export.EffectScene("r1", [], [], dialogue={**base_dlg, "dialogue_opacity": 50})
        self.assertEqual(s1.revision, s2.revision)
        self.assertNotEqual(s1.revision, s3.revision)


if __name__ == "__main__":
    unittest.main()
