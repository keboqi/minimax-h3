"""Tests for Sound Stage virtual host avatar assignment, subtitle styles, and lip-sync tracks."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from h3_app.jobs import JOBS
from h3_app.virtual_hosts import store as vh_store
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.soundstage.page import install_soundstage_page
from h3_ui.soundstage.page_video import SUBTITLE_STYLE_IDS
from h3_ui.soundstage.project_visuals import planning_export


class _FakeStore:
    def __init__(self, data: dict):
        self._projects = {"Demo": (dict(data), None)}

    def soundstage_projects(self):
        return [(name, bool(res)) for name, (_d, res) in self._projects.items()]

    def soundstage_project(self, name: str):
        return self._projects[name]

    def save_soundstage_project(self, name: str, data: dict, result=None):
        prev_res = self._projects.get(name, ({}, None))[1]
        self._projects[name] = (dict(data), result if result is not None else prev_res)

    @contextmanager
    def edit_soundstage_project(self, name: str, *, reset_result: bool = False):
        data, res = self._projects[name]
        copy = dict(data)
        yield copy
        self._projects[name] = (copy, None if reset_result else res)


class _FakeActions:
    generate_soundstage = None
    remix_soundstage = None
    regenerate_soundstage_line = None
    repair_soundstage_words = None
    rewrite_soundstage = None
    generate_voice = None
    generate_sound = None
    transcribe_voice = None


class SoundstageAvatarsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        self.runtime = type("RT", (), {"output_dir": self.root, "outputs_dir": self.root, "script_dir": Path.cwd()})()
        self.store.save_soundstage_project("Demo", {
            "title": "Harbor",
            "text": "Mia: Hello there.\nLeo: Good to see you.",
            "shown_slots": 2,
            "voice_0_save_name": "Mia",
            "voice_1_save_name": "Leo",
        })
        self.app = FastAPI()
        install_owner_cookie(self.app, self.store)
        install_soundstage_page(
            self.app,
            _FakeActions(),
            store=self.store,
            output_dir=self.root,
            takes_dir=lambda: self.root / "takes",
            runtime_config=lambda: self.runtime,
            gpu=False,
            video_export=planning_export(self.runtime),
        )
        self.client = TestClient(self.app)
        self.client.get("/soundstage/api/boot")

    def tearDown(self):
        self.tmp.cleanup()

    def test_static_avatar_assets_and_catalog_route_served(self):
        for asset in ("avatar.js", "avatar_picker.js", "avatar_picker.css", "dialogue_stage.js"):
            r = self.client.get(f"/soundstage/{asset}")
            self.assertEqual(r.status_code, 200, asset)
            self.assertTrue(len(r.text) > 50, asset)

        r = self.client.get("/soundstage/api/avatars")
        self.assertEqual(r.status_code, 200)
        avatars = r.json()["avatars"]
        self.assertTrue(any(a["id"] == "host-ren" for a in avatars))

    def test_slot_avatar_assignment_persists_in_project_payload(self):
        r = self.client.patch(
            "/soundstage/api/project/slot",
            params={"name": "Demo", "kind": "voice", "slot": 0},
            json={"avatar_id": "host-rin", "avatar_enabled": True, "avatar_flip": True},
        )
        self.assertEqual(r.status_code, 200)
        spk0 = r.json()["speakers"][0]
        self.assertEqual(spk0["avatar"], {"avatar_id": "host-rin", "enabled": True, "flip_x": True})

        # Unassigning avatar works cleanly
        r2 = self.client.patch(
            "/soundstage/api/project/slot",
            params={"name": "Demo", "kind": "voice", "slot": 0},
            json={"avatar_id": "", "avatar_enabled": False},
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["speakers"][0]["avatar"]["avatar_id"], "")
        self.assertEqual(r2.json()["speakers"][0]["avatar"]["enabled"], False)

    def test_video_subtitle_style_boot_and_patch_validation(self):
        boot = self.client.get("/soundstage/api/boot").json()
        style_ids = [item["id"] for item in boot["video"]["subtitle_styles"]]
        self.assertEqual(tuple(style_ids), SUBTITLE_STYLE_IDS)

        for style in ("vn", "rpg", "cinema", "classic"):
            r = self.client.patch(
                "/soundstage/api/project/video",
                params={"name": "Demo"},
                json={"video_subtitle_style": style},
            )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["video"]["subtitle_style"], style)

        bad = self.client.patch(
            "/soundstage/api/project/video",
            params={"name": "Demo"},
            json={"video_subtitle_style": "invalid_style"},
        )
        self.assertEqual(bad.status_code, 400)

        # Avatar size & dialogue box opacity persist and clamp/validate cleanly
        r_tune = self.client.patch(
            "/soundstage/api/project/video",
            params={"name": "Demo"},
            json={"video_avatar_size": 130, "video_dialogue_opacity": 45},
        )
        self.assertEqual(r_tune.status_code, 200)
        self.assertEqual(r_tune.json()["video"]["avatar_size"], 130)
        self.assertEqual(r_tune.json()["video"]["dialogue_opacity"], 45)

    def test_build_soundstage_avatar_tracks_gates_by_speaker_lines(self):
        wav_path = self.root / "mix.wav"
        sr = 24000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        tone = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        pcm16 = (np.clip(tone, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())

        lines = [
            {"speaker": "Mia", "start": 0.0, "end": 0.8, "text": "Hello"},
            {"speaker": "Leo", "start": 1.0, "end": 1.9, "text": "World"},
        ]
        tracks = vh_store.build_soundstage_avatar_tracks(wav_path, lines, fps=30)
        self.assertEqual(tracks["fps"], 30)
        self.assertIn("mia", tracks["speakers"])
        self.assertIn("leo", tracks["speakers"])
        mia_m = tracks["speakers"]["mia"]["mouth"]
        leo_m = tracks["speakers"]["leo"]["mouth"]
        # Mia is active around t=0.4s (frame 12) and silent around t=1.5s (frame 45)
        self.assertGreater(mia_m[12], 0.1)
        self.assertEqual(mia_m[45], 0.0)
        # Leo is silent around t=0.4s (frame 12) and active around t=1.5s (frame 45)
        self.assertEqual(leo_m[12], 0.0)
        self.assertGreater(leo_m[45], 0.1)

    def test_timeline_payload_preserves_bracket_cues_without_polluting_subtitles(self):
        from h3_ui.soundstage.page_common import timeline_payload

        settings = {
            "duration": 6.0,
            "chunks": [
                {
                    "name": "Elena",
                    "start": 0.0,
                    "end": 3.0,
                    "lines": [
                        {"text": "Wait, [turning on him, accusing] you <emphasis>knew</emphasis>?", "start": 0.0, "end": 1.8},
                        {"text": "Plain line with no cues.", "start": 1.9, "end": 3.0},
                    ],
                },
                {
                    "name": "Marcus",
                    "start": 3.1,
                    "end": 5.5,
                    "lines": [
                        {"text": "We had no choice, [heavy with regret] Elena. [sighs]", "start": 3.1, "end": 5.5},
                    ],
                },
            ],
        }
        tl = timeline_payload(settings)
        self.assertEqual(len(tl["lines"]), 3)
        self.assertNotIn("[", tl["lines"][0]["text"])
        self.assertIn("knew", tl["lines"][0]["text"])
        self.assertEqual(tl["lines"][0]["cues"], "[turning on him, accusing]")
        self.assertNotIn("cues", tl["lines"][1])
        self.assertEqual(tl["lines"][2]["text"], "We had no choice, Elena.")
        self.assertEqual(tl["lines"][2]["cues"], "[heavy with regret] [sighs]")


if __name__ == "__main__":
    unittest.main()
