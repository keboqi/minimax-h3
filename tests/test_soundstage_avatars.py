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
        with JOBS.lock:
            saved_records = dict(JOBS.records)
            JOBS.records.clear()
        def _restore_jobs():
            with JOBS.lock:
                JOBS.records.clear()
                JOBS.records.update(saved_records)
        self.addCleanup(_restore_jobs)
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
        self.assertEqual(boot["video"]["default_subtitle_style"], "cinema")
        self.assertEqual(boot["video"]["default_avatar_size"], 50)
        self.assertEqual(boot["video"]["default_dialogue_opacity"], 30)

        initial = self.client.get("/soundstage/api/project", params={"name": "Demo"}).json()["video"]
        self.assertEqual(initial["subtitle_style"], "cinema")
        self.assertEqual(initial["avatar_size"], 50)
        self.assertEqual(initial["avatar_hold"], 18)
        self.assertEqual(initial["dialogue_opacity"], 30)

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

        # Avatar size & dialogue box opacity persist and clamp/validate cleanly (including 0% box opacity).
        r_tune = self.client.patch(
            "/soundstage/api/project/video",
            params={"name": "Demo"},
            json={"video_avatar_size": 130, "video_avatar_hold": 0, "video_dialogue_opacity": 45},
        )
        self.assertEqual(r_tune.status_code, 200)
        self.assertEqual(r_tune.json()["video"]["avatar_size"], 130)
        self.assertEqual(r_tune.json()["video"]["avatar_hold"], 0)
        self.assertEqual(r_tune.json()["video"]["dialogue_opacity"], 45)

        r_zero = self.client.patch(
            "/soundstage/api/project/video",
            params={"name": "Demo"},
            json={"video_dialogue_opacity": 0},
        )
        self.assertEqual(r_zero.status_code, 200)
        self.assertEqual(r_zero.json()["video"]["dialogue_opacity"], 0)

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

    def test_build_soundstage_avatar_tracks_uses_dry_takes_without_bgm_bleed(self):
        sr = 24000
        # Full mixed master has loud BGM/SFX across the ENTIRE 2.0s timeline (even during Mia's silent hold!)
        t_mix = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        loud_bgm = (0.6 * np.sin(2 * np.pi * 300.0 * t_mix)).astype(np.float32)
        mix_wav = self.root / "loud_bgm_mix.wav"
        with wave.open(str(mix_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes((np.clip(loud_bgm, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())

        # Dry take for Mia: 0.4s voiced tone, then 0.6s DEAD SILENCE (e.g. <#0.6#> hold), then 0.4s voiced tone.
        takes_dir = self.root / "dry_takes"
        takes_dir.mkdir(exist_ok=True)
        dry_mia = np.zeros(int(sr * 1.4), dtype=np.float32)
        t_seg = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False, dtype=np.float32)
        dry_mia[: int(sr * 0.4)] = 0.35 * np.sin(2 * np.pi * 440.0 * t_seg)
        dry_mia[int(sr * 1.0) :] = 0.35 * np.sin(2 * np.pi * 440.0 * t_seg)
        with wave.open(str(takes_dir / "take_mia_01.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes((np.clip(dry_mia, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())

        chunks = [
            {
                "name": "Mia",
                "take": "take_mia_01",
                "start": 0.2,
                "end": 1.6,
                "lines": [{"text": "Wait... now!", "start": 0.2, "end": 1.6}],
            }
        ]
        lines = [{"speaker": "Mia", "start": 0.2, "end": 1.6, "text": "Wait... now!"}]
        tracks = vh_store.build_soundstage_avatar_tracks(
            mix_wav, lines, fps=30, chunks=chunks, takes_dir=takes_dir, duration_s=2.0
        )
        self.assertEqual(tracks["source"], "dry_takes")
        mia_m = tracks["speakers"]["mia"]["mouth"]
        # Voiced at t=0.4s (frame 12) and t=1.4s (frame 42), but silent at t=0.9s (frame 27) despite loud BGM!
        self.assertGreater(mia_m[12], 0.1)
        self.assertLess(mia_m[27], 0.02)
        self.assertGreater(mia_m[42], 0.1)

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

    def test_avatar_run_uses_progress_runs_and_blocks_take_cleanup_while_active(self):
        import threading
        import time
        from unittest.mock import patch

        from h3_app.errors import H3Error
        from h3_app.take_cleanup import ensure_project_idle
        from h3_app.virtual_hosts import creator

        started = threading.Event()
        release = threading.Event()

        def _fake_base(*, avatar_root, report=None, **_kwargs):
            if report:
                report("Painting portrait…")
            started.set()
            release.wait(timeout=5.0)
            draft_dir = avatar_root / "drafts" / "draft-test"
            draft_dir.mkdir(parents=True, exist_ok=True)
            (draft_dir / "base.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            return {"draft_id": "draft-test", "prompt": "Demo"}

        with (
            patch.object(creator, "image_model_available", return_value=True),
            patch.object(creator, "generate_base_avatar", side_effect=_fake_base),
        ):
            r = self.client.post(
                "/soundstage/api/avatars/create/base",
                data={"prompt": "Host portrait", "base_model": "gpt_image", "project_id": "Demo"},
            )
            self.assertEqual(r.status_code, 200, r.text)
            run_id = r.json()["run"]["id"]
            self.assertTrue(started.wait(timeout=5.0))
            try:
                with self.assertRaisesRegex(H3Error, "avatar generation"):
                    ensure_project_idle("soundstage", "Demo")
                mid = self.client.get(f"/soundstage/api/runs/{run_id}")
                self.assertEqual(mid.status_code, 200)
                mid_run = mid.json()["run"]
                self.assertTrue(mid_run["active"])
                self.assertEqual(mid_run["progress"]["stage"], "Painting portrait…")
                self.assertEqual(mid_run["progress"]["percent"], 15)
            finally:
                release.set()

            for _ in range(50):
                done = self.client.get(f"/soundstage/api/runs/{run_id}").json()["run"]
                if not done["active"]:
                    break
                time.sleep(0.05)
            self.assertFalse(done["active"])
            self.assertEqual(done["progress"]["percent"], 100)
            self.assertEqual(done["result"]["draft"]["draft_id"], "draft-test")
            # Once finished, take cleanup is no longer blocked.
            ensure_project_idle("soundstage", "Demo")

    def test_batch_queue_blocks_take_cleanup_for_queued_project(self):
        from h3_app.errors import H3Error
        from h3_app.take_cleanup import ensure_project_idle
        from h3_ui.page_queue import QueueItem, RunQueue

        # Grab the batches instance bound to the registered busy check via closure inspection.
        from h3_app.take_cleanup import _BUSY_CHECKS

        check = _BUSY_CHECKS[self.app]["soundstage"]
        batches = next(
            cell.cell_contents
            for cell in (check.__closure__ or ())
            if hasattr(cell.cell_contents, "queues") and hasattr(cell.cell_contents, "working")
        )
        queue = RunQueue(owner="tester", items=[QueueItem("Demo", "Demo")], session=None)
        with batches.lock:
            batches.queues["tester"] = queue
        try:
            with self.assertRaisesRegex(H3Error, "queued batch"):
                ensure_project_idle("soundstage", "Demo")
        finally:
            with batches.lock:
                batches.queues.pop("tester", None)
        ensure_project_idle("soundstage", "Demo")


if __name__ == "__main__":
    unittest.main()
