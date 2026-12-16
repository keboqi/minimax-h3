"""Tests for PR 11 workflow-specific production tools across all 4 Soundstage profiles."""

from __future__ import annotations

import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
import wave

from fastapi import FastAPI
from fastapi.testclient import TestClient

from h3_app.soundstage.hyperframes import STORY_PROFILES
from h3_app.soundstage.production_tools import (
    audit_story_continuity,
    freeze_cut,
    list_frozen_cuts,
    list_take_candidates,
    measure_audio_loudness,
    normalize_attribution,
    promote_frozen_cut,
    record_take_candidate,
    render_attribution_card_html,
    resolve_word_anchor_triggers,
    run_preflight_qc,
    select_take_candidate,
    summarize_broll_slots,
)
from h3_app.soundstage.visual_plan import edit_shot
from h3_app.jobs import JOBS
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.soundstage.page import install_soundstage_page


def _write_sine_wav(path: Path, *, amplitude: float = 0.25, seconds: float = 0.5, sample_rate: int = 24000) -> Path:
    n = int(sample_rate * seconds)
    samples = [int(max(-32767, min(32767, amplitude * 32767 * math.sin(2 * math.pi * 440 * i / sample_rate)))) for i in range(n)]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n}h", *samples))
    return path


class ProductionToolsDomainTests(unittest.TestCase):
    def test_story_profiles_declare_specialized_tools(self):
        for profile in ("story", "doc", "explainer", "podcast"):
            self.assertIn("tools", STORY_PROFILES[profile])
            self.assertTrue(len(STORY_PROFILES[profile]["tools"]) >= 3)

    def test_frozen_cuts_and_preflight_qc_gate(self):
        with TemporaryDirectory() as tmp:
            wav = _write_sine_wav(Path(tmp) / "master.wav", amplitude=0.22)
            metrics = measure_audio_loudness(wav)
            self.assertTrue(metrics["available"])
            self.assertTrue(metrics["peak_ok"])
            self.assertTrue(metrics["lufs_ok"])

            data = {"text": "Mia: Hello world.", "_draft_rev": 3, "_performance_rev": 2, "_render_rev": 2}
            cut1 = freeze_cut(data, label="Director Cut v1", result_file="master.wav", stills_revision="rev1")
            cut2 = freeze_cut(data, label="Client Review v2", result_file="master.wav", stills_revision="rev2", activate=False)
            self.assertEqual(len(list_frozen_cuts(data)), 2)
            self.assertEqual(data["_active_frozen_cut_id"], cut1["cut_id"])

            promoted = promote_frozen_cut(data, cut2["cut_id"])
            self.assertEqual(promoted["label"], "Client Review v2")
            self.assertEqual(data["_active_frozen_cut_id"], cut2["cut_id"])

            plan = {
                "shots": [
                    {
                        "id": "shot_1",
                        "mode": "hybrid",
                        "video": {"enabled": True, "rect": {"x": 50, "y": 50, "w": 40, "h": 40}},
                    }
                ]
            }
            record = {"revision": "rev2", "shots": [{"shot_id": "shot_1", "image": "s1.jpg"}]}
            mix_settings = {
                "lines": [{"speaker": "Mia", "text": "Hello world.", "words": {"items": [{"text": "Hello", "start": 0.0, "end": 0.4}]}}],
            }
            report = run_preflight_qc(
                data,
                result_path=wav,
                mix_settings=mix_settings,
                plan=plan,
                record=record,
                dialogue_style="rpg",
            )
            self.assertTrue(report["ready"])
            self.assertEqual(len(report["layout_issues"]), 1)  # y+h=90% > 64% safe band!
            safe_check = next(c for c in report["checks"] if c["id"] == "safe_band")
            self.assertEqual(safe_check["status"], "warn")

    def test_storytelling_take_audition_shelf_and_continuity_inspector(self):
        data = {
            "text": "<room street> Mia: Rain starts.\n<room cafe> Mia: Coffee is warm.",
        }
        record_take_candidate(data, 0, "take_a", score=0.72, note="calm")
        record_take_candidate(data, 0, "take_b", score=0.91, note="best")
        record_take_candidate(data, 0, "take_c", score=0.84, note="dramatic")
        record_take_candidate(data, 0, "take_d", score=0.50, note="dropped")
        shelf = list_take_candidates(data, line_index=0)["0"]
        self.assertEqual(len(shelf), 3)
        self.assertEqual([c["take_key"] for c in shelf], ["take_b", "take_c", "take_a"])
        selected = select_take_candidate(data, 0, "take_c")
        self.assertTrue(selected["selected"])

        plan = {
            "characters": {"mia": "Mia, a 10-year-old girl in a yellow raincoat"},
            "shots": [
                {"id": "shot_1", "effects": ["warm_glow"], "transition": "cut"},
                {"id": "shot_2", "effects": ["cold_tint"], "transition": "cut"},
            ],
        }
        report = audit_story_continuity(
            data,
            plan,
            voices={"Mia": "A deep gravelly 65-year-old man."},
        )
        self.assertEqual(len(report["room_transitions"]), 1)
        self.assertEqual(report["room_transitions"][0]["from"], "street")
        self.assertEqual(report["room_transitions"][0]["to"], "cafe")
        self.assertEqual(len(report["lighting_shifts"]), 1)
        self.assertEqual(report["lighting_shifts"][0]["from_mood"], "warm")
        self.assertEqual(report["lighting_shifts"][0]["to_mood"], "cold")

    def test_documentary_attribution_and_broll_slot_summary(self):
        plan = {"shots": [{"id": "shot_1", "beat": "Archival intro", "prompt": "Harbor 1924", "transition": "cut"}]}
        updated = edit_shot(
            plan,
            0,
            attribution={"source": "National Archives", "credit": "Photo by J. Doe", "date": "1924", "license": "CC0"},
        )
        attr = updated["shots"][0]["attribution"]
        self.assertEqual(attr["source"], "National Archives")
        card_html = render_attribution_card_html(attr, dialogue_style="rpg")
        self.assertIn("National Archives", card_html)
        self.assertIn("top:12.0%", card_html)
        self.assertIsNone(normalize_attribution({}))

        slots = summarize_broll_slots([
            {
                "index": 0,
                "shot_id": "shot_1",
                "beat": "Dock footage",
                "start": 0.0,
                "end": 4.0,
                "video_url": "/clip.mp4",
                "video": {
                    "enabled": True,
                    "state": "ready",
                    "origin": "project",
                    "media_file": "clip.mp4",
                    "window": {"in_s": 0.5, "out_s": 3.5},
                    "loop": True,
                },
            }
        ])
        self.assertEqual(len(slots), 1)
        self.assertTrue(slots[0]["ready"])
        self.assertEqual(slots[0]["trim_in_s"], 0.5)
        self.assertEqual(slots[0]["trim_out_s"], 3.5)
        self.assertEqual(slots[0]["loop_mode"], "loop")

    def test_education_word_anchor_trigger_resolution(self):
        html = (
            '<div data-word-anchor="gradient descent" data-spotlight-region="loss_curve">Step 1</div>'
            '<div data-word-anchor="learning rate">Step 2</div>'
        )
        lines = [
            {
                "speaker": "Host",
                "start": 2.0,
                "end": 6.5,
                "text": "Watch gradient descent shrink with a smaller learning rate.",
                "words": {
                    "items": [
                        {"text": "Watch", "start": 2.0, "end": 2.3},
                        {"text": "gradient", "start": 2.4, "end": 2.9},
                        {"text": "descent", "start": 2.95, "end": 3.5},
                        {"text": "shrink", "start": 3.6, "end": 4.0},
                        {"text": "with", "start": 4.05, "end": 4.2},
                        {"text": "a", "start": 4.25, "end": 4.3},
                        {"text": "smaller", "start": 4.35, "end": 4.8},
                        {"text": "learning", "start": 4.85, "end": 5.4},
                        {"text": "rate.", "start": 5.45, "end": 6.0},
                    ]
                },
            }
        ]
        triggers = resolve_word_anchor_triggers(html, lines, shot_start=2.0, shot_end=7.0)
        self.assertEqual(len(triggers), 2)
        self.assertEqual(triggers[0]["anchor"], "gradient descent")
        self.assertEqual(triggers[0]["start_s"], 2.4)
        self.assertEqual(triggers[0]["end_s"], 3.5)
        self.assertEqual(triggers[0]["local_start_s"], 0.4)
        self.assertEqual(triggers[0]["spotlight_region"], "loss_curve")
        self.assertEqual(triggers[1]["anchor"], "learning rate")
        self.assertEqual(triggers[1]["start_s"], 4.85)
        self.assertEqual(triggers[1]["end_s"], 6.0)


class ProductionToolRoutesTests(unittest.TestCase):
    def test_production_routes_round_trip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prev_store = JOBS.store
            store = JOBS.store = WorkspaceStore(root / "state")
            self.addCleanup(setattr, JOBS, "store", prev_store)
            app = FastAPI()
            install_owner_cookie(app, store)
            from types import SimpleNamespace

            output_dir = root / "output"
            output_dir.mkdir(parents=True, exist_ok=True)
            takes_dir = root / "takes"
            takes_dir.mkdir(parents=True, exist_ok=True)
            actions = SimpleNamespace(
                enhance_soundstage_prompt=lambda *a, **kw: ("", ""),
                generate_soundstage=lambda *a, **kw: iter(()),
                remix_soundstage=lambda *a, **kw: iter(()),
                regenerate_soundstage_line=lambda *a, **kw: iter(()),
                sync_soundstage_script_sounds=None,
            )
            install_soundstage_page(app, actions, store=store, output_dir=output_dir, takes_dir=lambda: takes_dir)
            client = TestClient(app)
            client.get("/soundstage/api/boot")

            res = client.post("/soundstage/api/projects", json={"name": "Episode 1"})
            self.assertEqual(res.status_code, 200, res.text)
            client.patch("/soundstage/api/project/script", params={"name": "Episode 1"}, json={"text": "<room studio> Host: Hello."})

            # Freeze & promote cut
            frozen = client.post("/soundstage/api/project/cuts/freeze", params={"name": "Episode 1"}, json={"label": "RC1"}).json()
            self.assertEqual(frozen["cut"]["label"], "RC1")
            cuts = client.get("/soundstage/api/project/cuts", params={"name": "Episode 1"}).json()
            self.assertEqual(len(cuts["cuts"]), 1)
            promoted = client.post(f"/soundstage/api/project/cuts/{frozen['cut']['cut_id']}/promote", params={"name": "Episode 1"}).json()
            self.assertEqual(promoted["active_cut_id"], frozen["cut"]["cut_id"])

            # Pre-flight QC, continuity, take audition, b-roll slots, word anchors
            qc = client.get("/soundstage/api/project/preflight", params={"name": "Episode 1"}).json()["preflight"]
            self.assertFalse(qc["ready"])  # Not spoken yet
            cont = client.get("/soundstage/api/project/continuity", params={"name": "Episode 1"}).json()["continuity"]
            self.assertEqual(cont["rooms"], ["studio"])

            aud = client.post(
                "/soundstage/api/project/takes/audition",
                params={"name": "Episode 1"},
                json={"action": "record", "line_index": 0, "take_key": "t1", "score": 0.9},
            ).json()
            self.assertEqual(len(aud["candidates"]), 1)
            broll = client.get("/soundstage/api/project/broll/slots", params={"name": "Episode 1"}).json()
            self.assertEqual(broll["slots"], [])
            anchors = client.post(
                "/soundstage/api/project/word-anchors",
                params={"name": "Episode 1"},
                json={
                    "html": '<span data-word-anchor="hello">Hi</span>',
                    "lines": [{"start": 0.0, "end": 1.0, "words": {"items": [{"text": "Hello", "start": 0.1, "end": 0.5}]}}],
                },
            ).json()
            self.assertEqual(len(anchors["triggers"]), 1)
            self.assertEqual(anchors["triggers"][0]["start_s"], 0.1)


if __name__ == "__main__":
    unittest.main()
