"""Tests for Phase 5 Soundstage Review engine, API routes and Workshop CLI."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from h3_app.soundstage import visuals
from h3_app.soundstage.review import (
    mutate_review_approval,
    mutate_review_ignored,
    mutate_review_note,
    review_project,
)
from h3_app.workspace_store import WorkspaceStore
from h3_ui.soundstage.page_store import editing
from h3_ui.soundstage.production_tools import install_review_routes


def _make_runtime(root: Path):
    out = root / "outputs" / "comfy"
    out.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        output_dir=out,
        outputs_dir=root / "outputs",
        data_dir=root,
        workspace_dir=root,
        comfy_dir=root / "comfy",
    )


def _seed_project(store: WorkspaceStore, runtime, name: str = "ReviewDemo", *, bad_safe_band: bool = False):
    data = {
        "title": name,
        "script_mode": "Basic",
        "text": "Elena: (calmly) We have received the signal from the ridge.",
        "shown_slots": 1,
        "voice_0_save_name": "Elena",
        "voice_0_description": "Clear female investigative reporter, warm midrange, steady cadence. Clean dry studio speech, no music or noise.",
        "voice_0_preview_text": "We have been receiving the exact same signal from the northern ridge for three straight days without interruption.",
        "video_style": "Cinematic Film",
        "video_orientation": "landscape",
    }
    plan = {
        "characters": {"elena": "Investigative reporter in a dark coat"},
        "locations": {"ridge": "Misty mountain radio tower at dusk"},
        "props": {},
        "shots": [
            {
                "id": "shot_1",
                "mode": "image",
                "start": 0.0,
                "transition": "cut",
                "beat": "Opening signal",
                "prompt": "@elena stands near @ridge looking up at the storm.",
                "video": {
                    "enabled": True,
                    "state": "planned",
                    "description": "Slow storm clouds rolling past the radio mast.",
                    "rect": (
                        {"preset": "custom", "x": 10, "y": 50, "w": 40, "h": 35}
                        if bad_safe_band
                        else {"preset": "custom", "x": 10, "y": 15, "w": 40, "h": 35}
                    ),
                },
            }
        ],
    }
    data["visual_plan"] = {"plan": plan, "style": "Cinematic Film", "limit": 1}
    store.save_soundstage_project(name, data)
    return data


class SoundstageReviewTests(unittest.TestCase):
    def test_review_project_flags_safe_band_and_preserves_draft_rev_on_notes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkspaceStore(root / "h3.sqlite3")
            runtime = _make_runtime(root)
            _seed_project(store, runtime, "StormTest", bad_safe_band=True)

            report = review_project(store, runtime, "StormTest")
            self.assertGreaterEqual(report["summary"]["errors"], 1)
            self.assertTrue(any(i["category"] == "composition" and i["action"] == "fit_safe_area" for i in report["issues"]))
            self.assertFalse(report["export_preflight"]["can_export"])

            before_data, _ = store.soundstage_project("StormTest")
            before_rev = before_data.get("draft_rev", 0)
            with editing(store, "StormTest", bump=None) as data:
                notes = mutate_review_note(data, {"action": "add", "time": 12.5, "shot": 0, "shot_id": "shot_1", "category": "composition", "text": "Inset overlaps subtitle band"})
                self.assertEqual(len(notes), 1)
                mutate_review_ignored(data, "visuals:shot_1:planned_video", True)
                mutate_review_approval(data, "changes_requested", "Fix shot 1 inset")

            after_data, _ = store.soundstage_project("StormTest")
            self.assertEqual(after_data.get("draft_rev", 0), before_rev)

            report2 = review_project(store, runtime, "StormTest")
            self.assertEqual(report2["approval"]["status"], "changes_requested")
            self.assertEqual(report2["summary"]["open_notes"], 1)
            self.assertEqual(report2["notes"][0]["time"], 12.5)

    def test_review_http_routes_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkspaceStore(root / "h3.sqlite3")
            runtime = _make_runtime(root)
            _seed_project(store, runtime, "ApiDemo", bad_safe_band=False)

            app = FastAPI()
            install_review_routes(app, "/soundstage/api", lambda _req: "tester", store, lambda: runtime)
            client = TestClient(app)

            res = client.get("/soundstage/api/project/review", params={"name": "ApiDemo"})
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["project"], "ApiDemo")
            self.assertEqual(body["errors"], [])
            self.assertEqual(body["summary"]["errors"], 0)

            res_add = client.post(
                "/soundstage/api/project/review/notes",
                params={"name": "ApiDemo"},
                json={"action": "add", "time": 4.25, "category": "audio", "text": "Check pacing"},
            )
            self.assertEqual(res_add.status_code, 200)
            note_id = res_add.json()["notes"][0]["id"]
            self.assertEqual(res_add.json()["summary"]["open_notes"], 1)

            res_toggle = client.post(
                "/soundstage/api/project/review/notes",
                params={"name": "ApiDemo"},
                json={"action": "toggle", "id": note_id},
            )
            self.assertEqual(res_toggle.status_code, 200)
            self.assertEqual(res_toggle.json()["summary"]["open_notes"], 0)
            self.assertEqual(res_toggle.json()["summary"]["resolved_notes"], 1)

            res_ap = client.post(
                "/soundstage/api/project/review/approval",
                params={"name": "ApiDemo"},
                json={"status": "approved", "note": "Looks great"},
            )
            self.assertEqual(res_ap.status_code, 200)
            self.assertEqual(res_ap.json()["approval"]["status"], "approved")

            res_del = client.post(
                "/soundstage/api/project/review/notes",
                params={"name": "ApiDemo"},
                json={"action": "delete", "id": note_id},
            )
            self.assertEqual(res_del.status_code, 200)
            self.assertEqual(len(res_del.json()["notes"]), 0)

    def test_review_project_with_spoken_audio_and_exported_video(self) -> None:
        from h3_app.provenance import write_snapshot

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkspaceStore(root / "h3.sqlite3")
            runtime = _make_runtime(root)
            data = _seed_project(store, runtime, "SpokenDemo", bad_safe_band=False)

            audio = runtime.output_dir / "drama3" / "spoken_demo.wav"
            audio.parent.mkdir(parents=True, exist_ok=True)
            audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
            write_snapshot(
                audio,
                {"family": "Drama 3", "settings": {"duration": 12.0, "lines": [{"start": 0.0, "end": 4.0, "speaker": "Elena", "text": "We have received the signal."}]}},
            )
            with store.edit_soundstage_project("SpokenDemo", result=str(audio)):
                pass

            # No stills drawn yet and no rendered video: must not raise 500.
            report = review_project(store, runtime, "SpokenDemo")
            self.assertEqual(report["project"], "SpokenDemo")
            self.assertTrue(report["export_preflight"]["has_speech"])
            self.assertFalse(report["export_preflight"]["export_current"])

            # With an outdated illustrated video export on disk: flags export_outdated cleanly.
            video = audio.parent / f"{audio.stem}_illustrated_001.mp4"
            video.write_bytes(b"ftypmp42")
            write_snapshot(video, {"family": "Sound Stage illustrated video", "settings": {"stills": "old-rev"}})
            report2 = review_project(store, runtime, "SpokenDemo")
            self.assertTrue(any(i["id"].endswith(":export_outdated") for i in report2["issues"]))

    def test_workshop_cli_review_and_validate_share_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = Path(__file__).resolve().parents[1] / ".agents" / "skills" / "soundstage-workshop" / "scripts" / "workshop_sync.py"
            import importlib.util
            spec = importlib.util.spec_from_file_location("workshop_sync", script)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            store, runtime = mod._make_runtime(root)
            _seed_project(store, runtime, "CliDemo", bad_safe_band=True)

            proc = subprocess.run(
                [sys.executable, str(script), "review", "--workspace", str(root), "--project", "CliDemo", "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["project"], "CliDemo")
            self.assertGreaterEqual(payload["summary"]["errors"], 1)
            self.assertTrue(any("y=10%..64%" in e for e in payload["errors"]))


if __name__ == "__main__":
    unittest.main()
