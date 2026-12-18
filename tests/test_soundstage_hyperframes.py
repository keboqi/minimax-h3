"""Tests for Soundstage HyperFrame shot modes, optional pre-planned video slots, and API routes."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient

from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_app.provenance import write_snapshot
from h3_app.soundstage.hyperframes import (
    HYPERFRAME_TEMPLATES,
    inject_runtime_video_state,
    normalize_hyperframe,
    normalize_video_slot,
    read_hyperframe_bundle,
    render_hyperframe_template,
    save_hyperframe_bundle,
    validate_hyperframe_html,
    video_slot_is_planned,
    video_slot_is_ready,
)
from h3_app.soundstage.results import SOUNDSTAGE_FAMILY
from h3_app.soundstage.visual_plan import compile_plan, edit_shot, plan_request
from h3_app.soundstage.visuals import Shot, chosen_shots, shot_status
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.soundstage.bindings import SoundstageActions
from h3_ui.soundstage.effects_export import _static_shot_index
from h3_ui.soundstage.handlers import SoundstageHandlers, SoundstageServices
from h3_ui.soundstage.page import install_soundstage_page
from h3_ui.soundstage.page_video import effect_scene, stills_payload
from h3_ui.soundstage.visuals import VideoExport

API = "/soundstage/api"
NAME = {"name": "Doc Episode"}
LEGACY_PLAN = {
    "characters": {"mara": "Mara, documentary host in navy jacket"},
    "shots": [
        {
            "id": "shot_1",
            "cue": 0,
            "offset": 0.0,
            "start": 0.0,
            "transition": "cut",
            "beat": "Opening hook at the harbor.",
            "prompt": "Wide view of @mara on the misty harbor pier at dawn.",
            "effects": [],
        },
        {
            "id": "shot_2",
            "cue": 0,
            "offset": 0.5,
            "start": 4.0,
            "transition": "dissolve",
            "beat": "Data breakdown of signal growth.",
            "prompt": "Close-up of the glowing telemetry console.",
            "effects": [],
        },
    ],
}


class HyperframeUnitTests(unittest.TestCase):
    def test_all_builtin_templates_validate_and_hide_unfilled_video(self):
        planned_video = normalize_video_slot(
            {
                "enabled": True,
                "state": "planned",
                "description": "Drone pan over the northern ridge",
                "rect": {"preset": "split", "x": 50, "y": 8, "w": 46, "h": 84},
                "window": {"start": 0.5, "end": 3.5},
            },
            shot_duration=4.0,
        )
        self.assertTrue(video_slot_is_planned(planned_video))
        self.assertFalse(video_slot_is_ready(planned_video))

        for tpl_id in HYPERFRAME_TEMPLATES:
            html_doc = render_hyperframe_template(
                tpl_id,
                comp_id=f"test_{tpl_id}",
                duration=4.0,
                video=planned_video,
                video_url="",
                has_video=False,
                authoring=False,
            )
            check = validate_hyperframe_html(html_doc)
            self.assertTrue(check["ok"], f"{tpl_id} failed validation: {check['errors']}")
            self.assertIn('data-has-video="false"', html_doc)
            self.assertIn('data-authoring="false"', html_doc)
            self.assertIn('data-optional="true"', html_doc)

    def test_validator_rejects_external_network_and_missing_contract(self):
        bad_cdn = (
            '<!doctype html><div id="stage" data-composition-id="s1"></div>'
            '<script src="https://cdn.example.com/gsap.min.js"></script>'
            '<script>window.__timelines={s1:{seek(){}}};</script>'
        )
        res = validate_hyperframe_html(bad_cdn)
        self.assertFalse(res["ok"])
        self.assertTrue(any("External network" in e for e in res["errors"]))

        bad_fetch = (
            '<!doctype html><div id="stage" data-composition-id="s1"></div>'
            '<script>fetch("/secret"); window.__timelines={s1:{seek(){}}};</script>'
        )
        self.assertFalse(validate_hyperframe_html(bad_fetch)["ok"])

        missing_tl = '<!doctype html><div id="stage" data-composition-id="s1"></div>'
        self.assertFalse(validate_hyperframe_html(missing_tl)["ok"])

    def test_immutable_bundle_revisions_roundtrip(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            doc1 = render_hyperframe_template("kinetic_quote", comp_id="shot_1", duration=4.0)
            b1 = save_hyperframe_bundle(folder, "shot_1", doc1, meta={"origin": "manual"})
            self.assertEqual(b1["revision"], 1)
            doc2 = doc1.replace("A resonant moment.", "Updated quote")
            b2 = save_hyperframe_bundle(folder, "shot_1", doc2, meta={"origin": "ai"})
            self.assertEqual(b2["revision"], 2)

            latest, manifest = read_hyperframe_bundle(folder, "shot_1")
            self.assertEqual(manifest["active_revision"], 2)
            self.assertEqual(latest, doc2)
            older, _ = read_hyperframe_bundle(folder, "shot_1", revision=1)
            self.assertEqual(older, doc1)

    def test_inject_runtime_video_state_never_mutates_css_selectors(self):
        doc = render_hyperframe_template("split_chart_video", comp_id="shot_8", duration=6.0)
        patched_auth = inject_runtime_video_state(doc, duration=6.0, has_video=False, authoring=True)
        # CSS selector inside <style> must remain untouched!
        self.assertIn('#stage[data-has-video="false"][data-authoring="false"] .panel', patched_auth)
        self.assertIn('#stage[data-has-video="false"][data-authoring="false"] .hf-video-wrap[data-optional="true"]', patched_auth)
        # Only the #stage element tag receives data-authoring="true".
        self.assertIn('<div id="stage" data-composition-id="shot_8" data-duration="6.000" data-alpha="false" data-has-video="false" data-authoring="true">', patched_auth)

        patched_ready = inject_runtime_video_state(doc, duration=6.0, has_video=True, video_url="/clip.mp4", authoring=False)
        self.assertIn('#stage[data-has-video="false"][data-authoring="false"] .panel', patched_ready)
        self.assertIn('<div id="stage" data-composition-id="shot_8" data-duration="6.000" data-alpha="false" data-has-video="true" data-authoring="false">', patched_ready)

    def test_carry_shot_assets_preserves_hyperframes_when_draft_is_spoken(self):
        from h3_app.soundstage.visuals import carry_shot_assets, stills_dir

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            draft_audio = root / "draft.mp3"
            spoken_audio = root / "spoken.mp3"
            draft_folder = stills_dir(draft_audio, root)
            doc = render_hyperframe_template("route_map", comp_id="shot_1", duration=5.0)
            save_hyperframe_bundle(draft_folder, "shot_1", doc, meta={"origin": "ai"})
            carry_shot_assets(draft_audio, spoken_audio, root)
            carried, manifest = read_hyperframe_bundle(stills_dir(spoken_audio, root), "shot_1")
            self.assertEqual(carried, doc)
            self.assertEqual(manifest["active_revision"], 1)

    def test_compile_plan_edit_shot_and_motion_status_skip_image_draw(self):
        shots = compile_plan(LEGACY_PLAN, 8.0, "cinematic", 10)
        self.assertEqual([s.mode for s in shots], ["image", "image"])
        self.assertIsNone(shots[0].video)

        updated = edit_shot(
            LEGACY_PLAN,
            1,
            mode="motion",
            hyperframe={"template_id": "split_chart_video", "brief": "Growth bars"},
            video={
                "enabled": True,
                "state": "planned",
                "description": "Harbor aerial",
                "rect": {"preset": "split", "x": 50, "y": 8, "w": 46, "h": 84},
                "window": {"start": 0.5, "end": 3.5},
            },
        )
        compiled = compile_plan(updated, 8.0, "cinematic", 10)
        self.assertEqual(compiled[1].mode, "motion")
        self.assertEqual(compiled[1].hyperframe["template_id"], "split_chart_video")
        self.assertEqual(compiled[1].video["state"], "planned")

        # Pure motion shot is immediately ready without drawing an image still!
        self.assertEqual(shot_status(compiled[0], None), "todo")
        self.assertEqual(shot_status(compiled[1], None), "drawn")
        self.assertEqual(chosen_shots(compiled, [None, None], "missing"), [0])
        self.assertEqual(chosen_shots(compiled, [None, None], "all"), [0])

    def test_static_shot_index_and_effect_scene_for_modes_and_videos(self):
        planned_image = {
            "start": 0.0,
            "end": 4.0,
            "fade": 0.0,
            "mode": "image",
            "effects": [],
            "video": {"enabled": True, "state": "planned", "description": "Later B-roll"},
            "video_url": None,
        }
        ready_image = {
            "start": 4.0,
            "end": 8.0,
            "fade": 0.0,
            "mode": "image",
            "effects": [],
            "video": {"enabled": True, "state": "ready", "media_file": "clip.mp4"},
            "video_url": "/clips/1.mp4",
        }
        motion_shot = {
            "start": 8.0,
            "end": 12.0,
            "fade": 0.0,
            "mode": "motion",
            "effects": [],
        }
        timeline = [planned_image, ready_image, motion_shot]

        # Planned video on an image shot stays hidden -> frame remains static!
        self.assertEqual(_static_shot_index(timeline, 1.0), 0)
        # Ready video on an image shot -> dynamic frame (-1).
        self.assertEqual(_static_shot_index(timeline, 5.0), -1)
        # HyperFrame motion shot -> dynamic frame (-1).
        self.assertEqual(_static_shot_index(timeline, 9.0), -1)

        # EffectScene is not triggered by a lone planned video on a static image shot.
        self.assertIsNone(effect_scene({"revision": "r1", "shots": [planned_image]}, {"chunks": [], "sounds": []}))
        # EffectScene IS triggered by a ready video or a HyperFrame shot.
        self.assertIsNotNone(effect_scene({"revision": "r1", "shots": [ready_image]}, {"chunks": [], "sounds": []}))
        self.assertIsNotNone(effect_scene({"revision": "r1", "shots": [motion_shot]}, {"chunks": [], "sounds": []}))

    def test_plan_request_includes_story_profile_and_templates_when_non_story(self):
        settings = {
            "title": "Explainer",
            "duration": 10.0,
            "chunks": [{"name": "Host", "text": "Here is how it works.", "start": 0.0, "end": 5.0}],
            "sounds": [],
        }
        req_doc = json.loads(plan_request(settings, 4, story_profile="doc", planned_video_policy="placeholders"))
        self.assertEqual(req_doc["story_profile"]["id"], "doc")
        self.assertEqual(req_doc["planned_video_policy"]["id"], "placeholders")
        self.assertTrue(len(req_doc["hyperframe_templates"]) >= 6)


class HyperframeRouteTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        drama3 = self.root / "outputs" / "h3" / "drama3"
        drama3.mkdir(parents=True)
        self.output_dir = self.root / "outputs" / "h3"
        self.runtime = SimpleNamespace(
            outputs_dir=self.root / "outputs",
            output_dir=self.output_dir,
            input_dir=self.root / "input",
            prompt_systems={"Sound Stage visuals": Path("prompts/prompt_soundstage_visuals.txt")},
        )
        self.mix = drama3 / f"doc_20261108-120000_{uuid.uuid4().hex}.mp3"
        self.mix.write_bytes(b"ID3")
        write_snapshot(
            self.mix,
            {
                "family": SOUNDSTAGE_FAMILY,
                "settings": {
                    "duration": 8.0,
                    "chunks": [
                        {
                            "name": "Mara",
                            "text": "The harbor signal crossed the ridge.",
                            "take": "a" * 32,
                            "start": 0.0,
                            "end": 8.0,
                            "lines": [{"text": "The harbor signal crossed the ridge.", "start": 0.0, "end": 8.0}],
                        }
                    ],
                    "sounds": [],
                },
            },
        )
        deps = SimpleNamespace(
            resolve_result=lambda name: drama3 / Path(name).name,
            runtime_config=lambda: self.runtime,
            generation_services=lambda: None,
        )
        controller = SimpleNamespace(fields={"qwen__steps": SimpleNamespace(value=8)})
        self.export = VideoExport(controller, deps, lambda *a, **k: iter(()), [("Qwen Image", "qwen")])
        handlers = SoundstageHandlers(
            SoundstageServices(
                runtime_config=lambda: self.runtime,
                stage_file=lambda *args: "",
                generation_services=lambda: None,
                free_gpu=lambda: None,
            )
        )
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_soundstage_page(
            app,
            SoundstageActions.of(handlers, interrupt=lambda *args, **kwargs: ""),
            store=self.store,
            output_dir=self.root / "outputs",
            takes_dir=lambda: self.root / "takes",
            runtime_config=lambda: self.runtime,
            video_export=self.export,
            gpu=False,
        )
        self.client = TestClient(app)
        self.client.get(f"{API}/boot")
        self.store.save_soundstage_project("Doc Episode", {"text": "Mara: The harbor signal crossed the ridge.", "shown_slots": 1, "video_limit": 2})
        self.store.mark_soundstage_generated("Doc Episode", str(self.mix))
        # Apply a valid 2-shot plan.
        res = self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(LEGACY_PLAN)})
        self.assertEqual(res.status_code, 200, res.text)

    def test_boot_and_hyperframe_shot_lifecycle(self):
        boot = self.client.get(f"{API}/boot").json()
        self.assertIn("hyperframe_templates", boot["video"])
        self.assertGreaterEqual(len(boot["video"]["hyperframe_templates"]), 6)
        self.assertEqual([m["id"] for m in boot["video"]["shot_modes"]], ["image", "motion", "hybrid"])

        # Switch Shot 2 to HyperFrame with a pre-planned video slot (no clip yet).
        patch_res = self.client.patch(
            f"{API}/project/video/shot",
            params=NAME,
            json={
                "index": 1,
                "mode": "motion",
                "hyperframe": {"template_id": "split_chart_video", "brief": "Signal rise"},
                "video": {
                    "enabled": True,
                    "state": "planned",
                    "description": "Harbor fog time-lapse",
                    "rect": {"preset": "split", "x": 50, "y": 8, "w": 46, "h": 84},
                    "window": {"start": 0.5, "end": 3.5},
                },
            },
        )
        self.assertEqual(patch_res.status_code, 200, patch_res.text)
        data = patch_res.json()["video"]
        row2 = data["plan"]["rows"][1]
        self.assertEqual(row2["mode"], "motion")
        self.assertEqual(row2["status"], "drawn")
        self.assertEqual(row2["video"]["state"], "planned")
        self.assertIsNone(row2["video_url"])
        self.assertTrue(row2["hyperframe_url"])
        # Even with zero drawn still images, pure motion shots synthesize playable stills!
        self.assertIsNotNone(data["stills"])
        self.assertEqual(len(data["stills"]["shots"]), 1)
        self.assertEqual(data["stills"]["shots"][0]["mode"], "motion")

        # Serving the HyperFrame in runtime mode hides the planned video slot.
        hf_resp = self.client.get(row2["hyperframe_url"])
        self.assertEqual(hf_resp.status_code, 200)
        self.assertIn('data-has-video="false"', hf_resp.text)
        self.assertIn('data-authoring="false"', hf_resp.text)

        # Serving in authoring mode enables placeholder guides.
        hf_auth = self.client.get(row2["hyperframe_url"] + "&authoring=1")
        self.assertEqual(hf_auth.status_code, 200)
        self.assertIn('data-authoring="true"', hf_auth.text)
        self.assertIn("color-scheme: light", hf_auth.text)
        self.assertIn("background: transparent !important", hf_auth.text)

        # Save a custom HTML revision, reject unsafe network HTML, then restore.
        bad_save = self.client.post(
            f"{API}/project/video/hyperframe/save",
            params=NAME,
            json={"index": 1, "shot_id": row2["shot_id"], "html": '<script src="https://evil.invalid/x.js"></script>'},
        )
        self.assertEqual(bad_save.status_code, 400)

        custom_html = hf_resp.text.replace("Signal momentum across chapters", "Custom Signal Chart")
        good_save = self.client.post(
            f"{API}/project/video/hyperframe/save",
            params=NAME,
            json={"index": 1, "shot_id": row2["shot_id"], "html": custom_html},
        )
        self.assertEqual(good_save.status_code, 200, good_save.text)
        self.assertEqual(good_save.json()["revision"], 1)

        # Put a real video file in Media Library, list it, attach it, and confirm data-has-video="true".
        media_clip = self.output_dir / "broll_harbor.mp4"
        media_clip.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
        lib_res = self.client.get(f"{API}/video/media-library", params=NAME)
        self.assertEqual(lib_res.status_code, 200)
        items = lib_res.json()["items"]
        self.assertTrue(any(item["name"] == "broll_harbor.mp4" for item in items))

        attach_res = self.client.patch(
            f"{API}/project/video/shot",
            params=NAME,
            json={
                "index": 1,
                "video": {
                    "enabled": True,
                    "state": "ready",
                    "source": "media",
                    "media_file": "broll_harbor.mp4",
                    "origin": "media",
                },
            },
        )
        self.assertEqual(attach_res.status_code, 200, attach_res.text)
        row2_ready = attach_res.json()["video"]["plan"]["rows"][1]
        self.assertEqual(row2_ready["video"]["state"], "ready")
        self.assertTrue(row2_ready["video_url"])

        clip_resp = self.client.get(row2_ready["video_url"])
        self.assertEqual(clip_resp.status_code, 200)
        self.assertTrue(clip_resp.content.startswith(b"\x00\x00\x00\x18ftypmp42"))

        hf_with_vid = self.client.get(row2_ready["hyperframe_url"])
        self.assertEqual(hf_with_vid.status_code, 200)
        self.assertIn('data-has-video="true"', hf_with_vid.text)
        self.assertIn("broll_harbor.mp4", hf_with_vid.text)

        # Upload a local video to Shot 1 (Image + VFX mode) and verify ready attachment.
        upload_res = self.client.post(
            f"{API}/project/video/slot-video/upload",
            params=NAME,
            data={"index": "0"},
            files={"file": ("inset.mp4", b"\x00\x00\x00\x18ftypmp42" + b"\x11" * 32, "video/mp4")},
        )
        self.assertEqual(upload_res.status_code, 200, upload_res.text)
        row1 = upload_res.json()["video"]["plan"]["rows"][0]
        self.assertEqual(row1["video"]["state"], "ready")
        self.assertEqual(row1["video"]["origin"], "project")
        self.assertTrue(row1["video_url"])

    def test_export_website_keeps_custom_motion_html_and_embedded_video(self):
        from io import BytesIO
        from zipfile import ZipFile

        clip = self.output_dir / "harbor.mp4"
        clip.write_bytes(b"local video")
        edit = self.client.patch(f"{API}/project/video/shot", params=NAME, json={
            "index": 0, "mode": "motion", "hyperframe": {"template_id": "split_chart_video"},
            "video": {"enabled": True, "state": "ready", "media_file": clip.name, "origin": "media"},
        })
        self.assertEqual(edit.status_code, 200, edit.text)
        row = edit.json()["video"]["plan"]["rows"][0]
        html = self.client.get(row["hyperframe_url"]).text.replace("</body>", "<!-- my animation --></body>")
        saved = self.client.post(f"{API}/project/video/hyperframe/save", params=NAME, json={
            "index": 0, "shot_id": row["shot_id"], "html": html,
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        response = self.client.post(f"{API}/project/video/site", params=NAME)
        self.assertEqual(response.status_code, 200, response.content[:200])
        with ZipFile(BytesIO(response.content)) as archive:
            shot = json.loads(archive.read("scene.json"))["shots"][0]
            animation = archive.read(shot["hyperframe_url"]).decode()
            self.assertIn("my animation", animation)
            self.assertIn(f'src="{shot["video_url"]}"', animation)
            self.assertNotIn("/soundstage/api", animation)
            self.assertEqual(archive.read(shot["video_url"]), clip.read_bytes())

    def test_slot_video_generation_uses_minimax_h3_current_settings_and_target_resolution(self):
        from unittest.mock import patch
        import time
        from h3_app.generation.results import GenerationUpdate
        from h3_ui.soundstage.hyperframe_routes import _h3_slot_request, _slot_target_resolution

        # Verify target resolution calculation across presets & orientations.
        self.assertEqual(_slot_target_resolution({"export_resolution": "1080p", "orientation": "landscape"}, {"w": 100, "h": 100}), (1920, 1088))
        self.assertEqual(_slot_target_resolution({"export_resolution": "720p", "orientation": "landscape"}, {"w": 100, "h": 100}), (1280, 704))
        self.assertEqual(_slot_target_resolution({"export_resolution": "1080p", "orientation": "landscape"}, {"w": 46, "h": 84}), (896, 896))
        self.assertEqual(_slot_target_resolution({"export_resolution": "1080p", "orientation": "portrait"}, {"w": 100, "h": 100}), (1088, 1920))

        # Wire live MiniMax H3 settings and a fake GPU generation service.
        self.export.h3_settings = lambda _owner: {
            "model_profile": "Singularity",
            "steps": 6,
            "generation_mode": "Turbo",
            "turbo_variant": "LightX2V Turbo Fusion v1.0 / 4-step Full",
            "postprocess": "None",
            "first_image": "/stale/img.png",
        }
        req = _h3_slot_request("owner", self.export, prompt="Storm over cliffs", duration=4.5, width=896, height=896)
        self.assertEqual(req.media.mode, "Text to video")
        self.assertEqual(req.media.prompt, "Storm over cliffs")
        self.assertIsNone(req.media.first_image)
        self.assertEqual(req.sampling.model_profile, "Singularity")
        self.assertEqual(req.sampling.steps, 6)
        self.assertEqual(req.output.width, 896)
        self.assertEqual(req.output.height, 896)
        self.assertEqual(req.output.duration, 4.5)
        self.assertEqual(req.output.result_format, "Video")

        # End-to-end route test with GPU enabled + mocked h3_generation.generate.
        self.export.deps.generation_services = lambda: SimpleNamespace()
        app = FastAPI()
        install_owner_cookie(app, self.store)
        handlers = SoundstageHandlers(
            SoundstageServices(
                runtime_config=lambda: self.runtime,
                stage_file=lambda *args: "",
                generation_services=lambda: SimpleNamespace(),
                free_gpu=lambda: None,
            )
        )
        install_soundstage_page(
            app,
            SoundstageActions.of(handlers, interrupt=lambda *args, **kwargs: ""),
            store=self.store,
            output_dir=self.root / "outputs",
            takes_dir=lambda: self.root / "takes",
            runtime_config=lambda: self.runtime,
            video_export=self.export,
            gpu=True,
        )
        gpu_client = TestClient(app)
        gpu_client.get(f"{API}/boot")
        self.store.mark_soundstage_generated("Doc Episode", str(self.mix))
        self.store.save_soundstage_project("Doc Episode", {
            "text": "Mara: The harbor signal crossed the ridge.",
            "shown_slots": 1,
            "video_limit": 2,
            "video_style": "Warm gouache storybook illustration with soft brushwork",
            "video_export_resolution": "1080p",
            "video_orientation": "landscape",
        })
        self.assertEqual(
            gpu_client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(LEGACY_PLAN)}).status_code,
            200,
        )
        # Shot 1: enabled with match_style=False; Shot 2: enabled with match_style=True (default).
        self.assertEqual(
            gpu_client.patch(
                f"{API}/project/video/shot",
                params=NAME,
                json={
                    "index": 0,
                    "video": {
                        "enabled": True,
                        "state": "planned",
                        "description": "Archival monochrome oscilloscope screen",
                        "match_style": False,
                        "rect": {"preset": "pip", "x": 66, "y": 60, "w": 30, "h": 34},
                        "window": {"start": 0.0, "end": 3.0},
                    },
                },
            ).status_code,
            200,
        )
        self.assertEqual(
            gpu_client.patch(
                f"{API}/project/video/shot",
                params=NAME,
                json={
                    "index": 1,
                    "mode": "motion",
                    "video": {
                        "enabled": True,
                        "state": "planned",
                        "description": "Harbor radar sweep at night",
                        "match_style": True,
                        "rect": {"preset": "split", "x": 50, "y": 8, "w": 46, "h": 84},
                        "window": {"start": 0.5, "end": 3.5},
                    },
                },
            ).status_code,
            200,
        )

        captured_reqs = []
        enhanced_inputs = []
        fake_mp4 = self.output_dir / "generated_h3_clip.mp4"
        fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x22" * 64)

        def fake_generate(h3_req, _services, _runtime, *, run_context):
            self.assertIsInstance(run_context, dict)
            captured_reqs.append(h3_req)
            yield GenerationUpdate(str(fake_mp4), "Done.")

        def fake_enhance(**kwargs):
            enhanced_inputs.append(kwargs["prompt"])
            return f"ENHANCED: {kwargs['prompt']}", "Enhanced."

        # 1) Generate missing with enhance_prompt=False: check match_style=False vs match_style=True.
        with patch("h3_app.generation.h3.generate", side_effect=fake_generate):
            gen_res = gpu_client.post(f"{API}/project/video/slot-video/generate", params=NAME, json={"which": "missing", "enhance_prompt": False})
            self.assertEqual(gen_res.status_code, 200, gen_res.text)
            for _ in range(60):
                proj = gpu_client.get(f"{API}/project", params=NAME).json()
                rows = proj["video"]["plan"]["rows"]
                if all(r["video"]["state"] == "ready" for r in rows):
                    break
                time.sleep(0.05)

        self.assertEqual(len(captured_reqs), 2)
        self.assertTrue(proj["video"]["enhance_video_prompt"])
        self.assertEqual(captured_reqs[0].sampling.model_profile, "Singularity")
        self.assertEqual(captured_reqs[0].sampling.steps, 6)
        self.assertNotIn("gouache", captured_reqs[0].media.prompt.lower())
        self.assertIn("gouache", captured_reqs[1].media.prompt.lower())
        self.assertEqual((captured_reqs[1].output.width, captured_reqs[1].output.height), (896, 896))
        self.assertEqual(captured_reqs[1].output.duration, 3.0)

        # 2) Generate ALL again with enhance_prompt=True: regenerates both already-ready slots via enhance_h3_prompt!
        captured_reqs.clear()
        with patch("h3_app.generation.h3.generate", side_effect=fake_generate), \
                patch("h3_app.prompt_writers.h3.enhance_h3_prompt", side_effect=fake_enhance):
            gen_all = gpu_client.post(f"{API}/project/video/slot-video/generate", params=NAME, json={"which": "all", "enhance_prompt": True})
            self.assertEqual(gen_all.status_code, 200, gen_all.text)
            for _ in range(60):
                proj2 = gpu_client.get(f"{API}/project", params=NAME).json()
                if len(captured_reqs) == 2 and not proj2["video_run"]["active"]:
                    break
                time.sleep(0.05)

        self.assertEqual(len(enhanced_inputs), 2)
        self.assertEqual(len(captured_reqs), 2)
        self.assertTrue(captured_reqs[0].media.prompt.startswith("ENHANCED: "))
        self.assertNotIn("gouache", enhanced_inputs[0].lower())
        self.assertIn("gouache", enhanced_inputs[1].lower())

    def test_slot_video_acquires_gpu_lease_and_supports_interrupt(self):
        import threading
        import time
        from unittest.mock import patch

        from h3_app.generation.results import GenerationUpdate
        from h3_app.jobs import CURRENT_JOB, JOBS, JobCancelled

        self.export.deps.generation_services = lambda: SimpleNamespace()
        interrupt_calls = []

        def fake_interrupt(session, *, family, job_id):
            interrupt_calls.append((family, job_id))
            JOBS.cancel(JOBS.records[job_id].owner, family, lambda *_a, **_k: {}, lambda *_a, **_k: {}, job_id=job_id)
            return "Interrupted H3 slot video."

        app = FastAPI()
        install_owner_cookie(app, self.store)
        handlers = SoundstageHandlers(
            SoundstageServices(
                runtime_config=lambda: self.runtime,
                stage_file=lambda *args: "",
                generation_services=lambda: SimpleNamespace(),
                free_gpu=lambda: None,
            )
        )
        install_soundstage_page(
            app,
            SoundstageActions.of(handlers, interrupt=fake_interrupt),
            store=self.store,
            output_dir=self.root / "outputs",
            takes_dir=lambda: self.root / "takes",
            runtime_config=lambda: self.runtime,
            interrupt=fake_interrupt,
            video_export=self.export,
            gpu=True,
        )
        gpu_client = TestClient(app)
        gpu_client.get(f"{API}/boot")
        self.store.mark_soundstage_generated("Doc Episode", str(self.mix))
        self.store.save_soundstage_project("Doc Episode", {
            "text": "Mara: The harbor signal crossed the ridge.",
            "shown_slots": 1,
            "video_limit": 2,
        })
        self.assertEqual(
            gpu_client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(LEGACY_PLAN)}).status_code,
            200,
        )
        self.assertEqual(
            gpu_client.patch(
                f"{API}/project/video/shot",
                params=NAME,
                json={
                    "index": 0,
                    "video": {
                        "enabled": True,
                        "state": "planned",
                        "description": "Radar sweep",
                        "window": {"start": 0.0, "end": 2.0},
                    },
                },
            ).status_code,
            200,
        )

        claimed_families = []
        hook = lambda fam: claimed_families.append(fam)
        JOBS.gpu_claim_hooks.append(hook)
        self.addCleanup(lambda: JOBS.gpu_claim_hooks.remove(hook) if hook in JOBS.gpu_claim_hooks else None)

        started = threading.Event()
        observed_job = {}

        def fake_generate_blocking(_req, _services, _runtime, *, run_context):
            job = CURRENT_JOB.get()
            observed_job["job"] = job
            observed_job["family"] = job.family if job else None
            observed_job["has_gpu"] = job.has_gpu if job else False
            started.set()
            for _ in range(100):
                if job and job.cancelled.is_set():
                    raise JobCancelled("Cancelled by test.")
                yield GenerationUpdate(None, "Sampling…")
                time.sleep(0.02)

        with patch("h3_app.generation.h3.generate", side_effect=fake_generate_blocking):
            res = gpu_client.post(
                f"{API}/project/video/slot-video/generate",
                params=NAME,
                json={"index": 0, "enhance_prompt": False},
            )
            self.assertEqual(res.status_code, 200, res.text)
            self.assertTrue(started.wait(timeout=5.0))
            try:
                self.assertEqual(observed_job["family"], "h3")
                self.assertTrue(observed_job["has_gpu"])
                self.assertIn("h3", claimed_families)

                stop_res = gpu_client.post(f"{API}/project/video/interrupt", params=NAME)
                self.assertEqual(stop_res.status_code, 200, stop_res.text)
                self.assertEqual(stop_res.json()["message"], "Interrupted H3 slot video.")
                self.assertEqual(len(interrupt_calls), 1)
                self.assertEqual(interrupt_calls[0][0], "h3")
                self.assertEqual(interrupt_calls[0][1], observed_job["job"].id)
            finally:
                if observed_job.get("job") is not None:
                    observed_job["job"].cancelled.set()
                run_state = None
                for _ in range(60):
                    run_state = gpu_client.get(f"{API}/project", params=NAME).json()["video_run"]
                    if not run_state["active"]:
                        break
                    time.sleep(0.05)
            self.assertFalse(run_state["active"])

    def test_generate_hyperframe_runs_async_without_holding_runs_lock(self):
        import threading
        import time
        from unittest.mock import patch

        self.assertEqual(
            self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(LEGACY_PLAN)}).status_code,
            200,
        )
        # Create a second project so we can prove runs.lock is not blocked server-wide during LLM generation.
        self.store.save_soundstage_project("Other Project", {"text": "Mia: Hello.", "shown_slots": 1, "video_limit": 2})

        llm_entered = threading.Event()
        llm_release = threading.Event()
        captured_calls = []
        valid_html = (
            "<!doctype html><html><body>"
            "<div data-composition-id='shot_2' data-duration='4.0'>Hello</div>"
            "<script>window.__timelines={'shot_2':{seek(t){}}};</script></body></html>"
        )

        def slow_write_prompt(**kwargs):
            captured_calls.append(kwargs)
            llm_entered.set()
            llm_release.wait(timeout=5.0)
            return valid_html, "Done"

        with patch("h3_ui.soundstage.hyperframe_routes.write_prompt", side_effect=slow_write_prompt):
            res = self.client.post(
                f"{API}/project/video/hyperframe/generate",
                params=NAME,
                json={"index": 1, "brief": "Animated waveform title card", "mode": "motion"},
            )
            self.assertEqual(res.status_code, 200, res.text)
            self.assertEqual(res.json()["video_run"]["kind"], "hyperframe")
            self.assertTrue(llm_entered.wait(timeout=5.0))
            try:
                # While the LLM is still blocked, routes that acquire runs.lock on another project must not deadlock or stall.
                other_reply = self.client.post(
                    f"{API}/project/video/reply",
                    params={"name": "Other Project"},
                    json={"reply": json.dumps(LEGACY_PLAN)},
                )
                self.assertEqual(other_reply.status_code, 200, other_reply.text)
            finally:
                llm_release.set()

            for _ in range(60):
                proj = self.client.get(f"{API}/project", params=NAME).json()
                if not proj["video_run"]["active"]:
                    break
                time.sleep(0.05)
            self.assertFalse(proj["video_run"]["active"])
            self.assertIsNone(proj["video_run"]["error"])
            self.assertEqual(len(captured_calls), 1)
            self.assertIsInstance(captured_calls[0]["system_path"], Path)
            self.assertEqual(captured_calls[0]["system_path"].name, "prompt_soundstage_hyperframe.txt")
            self.assertTrue(captured_calls[0]["system_path"].is_file())
            self.assertIn("Animated waveform title card", captured_calls[0]["request_text"])
            self.assertIn("The harbor signal crossed the ridge.", captured_calls[0]["request_text"])
            row2 = proj["video"]["plan"]["rows"][1]
            self.assertTrue(row2["hyperframe"]["custom"])
            self.assertEqual(row2["hyperframe"]["revision"], 1)

    def test_upload_slot_video_streams_and_enforces_size_limit(self):
        from unittest.mock import patch
        from h3_ui.soundstage import hyperframe_routes, visuals

        self.assertEqual(
            self.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(LEGACY_PLAN)}).status_code,
            200,
        )
        videos_dir = visuals.stills_dir(self.mix, self.output_dir) / "videos"
        with patch.object(hyperframe_routes, "SLOT_VIDEO_UPLOAD_MAX_BYTES", 64), \
                patch.object(hyperframe_routes, "SLOT_VIDEO_UPLOAD_CHUNK_BYTES", 16):
            too_big = self.client.post(
                f"{API}/project/video/slot-video/upload",
                params=NAME,
                data={"index": "0"},
                files={"file": ("huge.mp4", b"\x00" * 128, "video/mp4")},
            )
            self.assertEqual(too_big.status_code, 400)
            self.assertIn("limit", too_big.json()["error"].lower())
            # No partial staging files left behind.
            leftover = list(videos_dir.glob("*.part")) if videos_dir.exists() else []
            self.assertEqual(leftover, [])


if __name__ == "__main__":
    unittest.main()
