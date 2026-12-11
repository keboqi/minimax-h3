"""Regression tests for Soundstage UI/UX & backend refinements."""

from __future__ import annotations

import contextvars
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np

from h3_app.audio.breeze_script import (
    TRANSLATE_MODE_LINE_BY_LINE,
    TRANSLATE_MODE_SINGLE,
    adapt_drama3_lines_for_breeze,
)
from h3_app.audio.serving.omni_client import OmniBreezeServer
from h3_app.soundstage.results import lossless_master_for, lossless_master_path
from h3_app.drama3.serving.alignment import align_takes
from h3_app.soundstage.visuals import EXPORT_RESOLUTIONS, video_size_for
from h3_app.jobs import JOBS
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.soundstage.page import install_soundstage_page


class _FakeActions:
    sync_soundstage_script_sounds = None

    def generate_soundstage(self, *args, **kwargs):
        yield None, "ok"

    def remix_soundstage(self, *args, **kwargs):
        yield None, "ok"

    def regenerate_soundstage_line(self, *args, **kwargs):
        yield None, "ok"

    def repair_soundstage_words(self, *args, **kwargs):
        yield None, "ok"

    def apply_soundstage_writer_reply(self, reply_raw, before, speaker_mode, *slots, strict_source=False):
        from h3_ui.soundstage.controls import SOUNDSTAGE_VOICE_SLOTS, UPLOAD_VOICE

        data = json.loads(reply_raw)
        script = data.get("script", "")
        speakers = data.get("speakers") or []
        details = []
        for idx in range(SOUNDSTAGE_VOICE_SLOTS):
            spk = speakers[idx] if idx < len(speakers) else {}
            details.extend([
                spk.get("description", ""),
                spk.get("preview_text", ""),
                spk.get("name", ""),
            ])
        shown = max(1, len(speakers))
        vis = [None] * (SOUNDSTAGE_VOICE_SLOTS + 2)
        presets = [UPLOAD_VOICE] * SOUNDSTAGE_VOICE_SLOTS
        return [script, "Script ready.", *details, shown, *vis, *presets, data.get("title", "")]


class SoundstageRefinementApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        self.runtime = SimpleNamespace(
            output_dir=self.root / "output",
            outputs_dir=self.root / "output",
            comfy_dir=self.root / "ComfyUI",
            script_dir=self.root,
            request_timeout=30.0,
        )
        self.runtime.output_dir.mkdir(parents=True, exist_ok=True)
        self.app = FastAPI()
        install_owner_cookie(self.app, self.store)
        video_export = SimpleNamespace(
            engines=[("GPT Image", "gpt_image")],
            deps=SimpleNamespace(runtime_config=lambda: self.runtime),
            values=lambda owner: [],
            controller=SimpleNamespace(fields=()),
            generate=lambda *a, **kw: iter(()),
        )
        install_soundstage_page(
            self.app,
            _FakeActions(),
            store=self.store,
            output_dir=self.root / "page-output",
            takes_dir=lambda: self.root / "takes",
            runtime_config=lambda: self.runtime,
            gpu=True,
            interrupt=lambda session, **kw: "Interrupted.",
            video_export=video_export,
        )
        self.client = TestClient(self.app)
        self.client.get("/soundstage/api/boot")

    def tearDown(self):
        self.tmp.cleanup()

    def test_capabilities_returns_populated_effect_kinds(self):
        resp = self.client.get("/soundstage/api/capabilities")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["effect_kinds"].get("push_in"), "camera")
        self.assertEqual(body["effect_kinds"].get("rain"), "atmosphere")
        self.assertEqual(body["effect_kinds"].get("warm_glow"), "lighting")

    def test_prepare_new_project_and_visual_plan_reply_succeeds(self):
        reply = json.dumps({
            "script": "Mia: Hello there.\nLeo: Welcome back.",
            "speakers": [
                {"name": "Mia", "description": "A female voice: warm", "preview_text": "Hello."},
                {"name": "Leo", "description": "A male voice: calm", "preview_text": "Welcome."},
            ],
        })
        visual_reply = json.dumps({
            "shots": [
                {"cue": 0, "offset": 0, "transition": "cut", "beat": "Greeting", "prompt": "Mia smiles."},
                {"cue": 1, "offset": 0, "transition": "dissolve", "beat": "Reply", "prompt": "Leo nods."},
            ]
        })
        resp = self.client.post(
            "/soundstage/api/project/prepare",
            params={"name": "Fresh Chapter"},
            json={
                "source": "Mia: Hello there.\nLeo: Welcome back.",
                "reply": reply,
                "visuals": {"settings": {"video_limit": 2}, "reply": visual_reply},
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["prepare_revision"], 1)
        self.assertEqual(body["project"]["name"], "Fresh Chapter")
        self.assertEqual(len(body["project"]["video"]["plan"]["rows"]), 2)

    def test_project_rename_duplicate_delete_and_sidecar_migration(self):
        self.client.post("/soundstage/api/projects", json={"name": "Chapter 1"})
        digest_old = hashlib.sha256(b"Chapter 1").hexdigest()
        plan_dir = self.runtime.output_dir / ".soundstage" / "plans"
        plan_dir.mkdir(parents=True, exist_ok=True)
        old_plan = plan_dir / f".{digest_old}.visual_plan.json"
        old_plan.write_text('{"limit": 4}', encoding="utf-8")
        stills_dir = self.runtime.output_dir / ".soundstage" / "stills"
        (stills_dir / digest_old).mkdir(parents=True)
        (stills_dir / digest_old / "shot.jpg").write_bytes(b"shot")

        ren = self.client.patch(
            "/soundstage/api/project/rename",
            params={"name": "Chapter 1"},
            json={"new_name": "Chapter One"},
        )
        self.assertEqual(ren.status_code, 200, ren.text)
        self.assertEqual(ren.json()["name"], "Chapter One")
        digest_new = hashlib.sha256(b"Chapter One").hexdigest()
        self.assertFalse(old_plan.exists())
        self.assertTrue((plan_dir / f".{digest_new}.visual_plan.json").is_file())
        self.assertEqual((stills_dir / digest_new / "shot.jpg").read_bytes(), b"shot")

        dup = self.client.post(
            "/soundstage/api/project/duplicate",
            params={"name": "Chapter One"},
            json={"new_name": "Chapter Two"},
        )
        self.assertEqual(dup.status_code, 200, dup.text)
        self.assertEqual(dup.json()["name"], "Chapter Two")

        dele = self.client.delete("/soundstage/api/project", params={"name": "Chapter One"})
        self.assertEqual(dele.status_code, 200, dele.text)
        self.assertFalse((plan_dir / f".{digest_new}.visual_plan.json").exists())
        self.assertFalse((stills_dir / digest_new).exists())

    def test_cast_sync_from_script_rename_in_script_and_delete_any_slot(self):
        self.client.post("/soundstage/api/projects", json={"name": "Cast Demo"})
        self.client.patch(
            "/soundstage/api/project/script",
            params={"name": "Cast Demo"},
            json={"text": "Mia: Hi!\nLeo: Hey!\nSam: Ready."},
        )
        synced = self.client.post("/soundstage/api/project/cast/sync-from-script", params={"name": "Cast Demo"})
        self.assertEqual(synced.status_code, 200, synced.text)
        names = [s["name"] for s in synced.json()["speakers"]]
        self.assertEqual(names[:3], ["Mia", "Leo", "Sam"])

        renamed = self.client.patch(
            "/soundstage/api/project/slot",
            params={"name": "Cast Demo", "kind": "voice", "slot": 1},
            json={"save_name": "Lucas", "rename_in_script": True},
        )
        self.assertEqual(renamed.status_code, 200, renamed.text)
        self.assertIn("Lucas: Hey!", renamed.json()["script"]["text"])

        removed = self.client.delete(
            "/soundstage/api/project/slot",
            params={"name": "Cast Demo", "kind": "voice", "slot": 1},
        )
        self.assertEqual(removed.status_code, 200, removed.text)
        self.assertEqual([s["name"] for s in removed.json()["speakers"]], ["Mia", "Sam"])

    def test_video_export_resolution_setting_and_subtitles_download(self):
        self.client.post("/soundstage/api/projects", json={"name": "Sub Demo"})
        res = self.client.patch(
            "/soundstage/api/project/video",
            params={"name": "Sub Demo"},
            json={"video_export_resolution": "1080p"},
        )
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json()["video"]["export_resolution"], "1080p")
        self.assertEqual(video_size_for("landscape", "1080p"), (1920, 1080))
        self.assertEqual(video_size_for("portrait", "1080p"), (1080, 1920))
        self.assertIn("1080p", EXPORT_RESOLUTIONS)

        mix_path = self.runtime.output_dir / "drama3" / "demo_mix.mp3"
        mix_path.parent.mkdir(parents=True, exist_ok=True)
        mix_path.write_bytes(b"ID3")
        from h3_app.provenance import write_snapshot
        write_snapshot(mix_path, {
            "family": "Drama 3",
            "settings": {
                "duration": 3.0,
                "chunks": [{"name": "Mia", "text": "Hello world.", "start": 0.2, "end": 1.8}],
            },
        })
        self.store.mark_soundstage_generated("Sub Demo", str(mix_path))

        srt = self.client.get("/soundstage/api/subtitles", params={"name": "Sub Demo", "format": "srt"})
        self.assertEqual(srt.status_code, 200)
        self.assertIn("00:00:00,200 --> 00:00:01,800", srt.text)
        self.assertIn("Mia: Hello world.", srt.text)

        vtt = self.client.get("/soundstage/api/subtitles", params={"name": "Sub Demo", "format": "vtt"})
        self.assertEqual(vtt.status_code, 200)
        self.assertTrue(vtt.text.startswith("WEBVTT"))


class SoundstageBackendPipelineRefinementTests(unittest.TestCase):
    def test_batched_align_takes_uses_single_align_words_call_and_caches(self):
        t1 = SimpleNamespace(
            chunk=SimpleNamespace(lines=("Hello there.",), text="Hello there."),
            samples=np.full(1600, 0.2, dtype=np.float32),
            rate=1000,
        )
        t2 = SimpleNamespace(
            chunk=SimpleNamespace(lines=("Good night.",), text="Good night."),
            samples=np.full(1500, 0.2, dtype=np.float32),
            rate=1000,
        )
        reply = {
            "words": [
                [{"text": "Hello", "start": 0.1, "end": 0.5}, {"text": "there", "start": 0.6, "end": 1.1}],
                [{"text": "Good", "start": 0.1, "end": 0.4}, {"text": "night", "start": 0.5, "end": 1.0}],
            ],
            "errors": ["", ""],
        }
        with tempfile.TemporaryDirectory() as root, patch("h3_app.dubbing.tools.run", return_value=reply) as run:
            first = align_takes([t1, t2], root, None, free_gpu=lambda: None)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0], "align_words")
            self.assertIsNone(first[0][2])
            self.assertIsNone(first[1][2])
            second = align_takes([t1, t2], root, None, free_gpu=lambda: None)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(second, first)

    def test_lossless_master_path_and_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            mix = Path(tmp) / "drama3" / "story_123.mp3"
            mix.parent.mkdir(parents=True, exist_ok=True)
            mix.write_bytes(b"mp3")
            self.assertIsNone(lossless_master_for(mix))
            master = lossless_master_path(mix)
            master.parent.mkdir(parents=True, exist_ok=True)
            master.write_bytes(b"RIFF")
            self.assertEqual(lossless_master_for(mix), master)

    def test_omni_breeze_server_skips_release_while_request_active(self):
        runtime = SimpleNamespace(comfy_dir=Path("."), script_dir=Path("."))
        server = OmniBreezeServer(runtime)
        server.process = MagicMock()
        server.process.poll.return_value = None
        server._active_requests = 1
        with patch.object(server, "stop") as stop_mock:
            server.release()
            stop_mock.assert_not_called()

    def test_breeze_script_line_by_line_propagates_contextvar_and_single_chunks(self):
        marker = contextvars.ContextVar("test_marker", default="missing")
        seen = []

        def fake_batch(payload_items, **kwargs):
            seen.append((marker.get(), len(payload_items)))
            return (
                {
                    item["id"]: {
                        "id": item["id"],
                        "language": "en",
                        "instructions": "warm",
                        "text": item["drama3_line"],
                    }
                    for item in payload_items
                },
                "llm",
            )

        items = [
            {"id": str(i), "speaker": "Mia", "text": f"[softly] Line number {i}.", "cast_hint": ""}
            for i in range(45)
        ]
        token = marker.set("session-key-ok")
        try:
            with patch("h3_app.audio.breeze_script._request_llm_batch", side_effect=fake_batch):
                out_single = adapt_drama3_lines_for_breeze(items, mode=TRANSLATE_MODE_SINGLE, runtime=None)
                self.assertEqual(len(out_single), 45)
                self.assertEqual([size for _, size in seen], [40, 5])
                seen.clear()
                out_lbl = adapt_drama3_lines_for_breeze(items[:4], mode=TRANSLATE_MODE_LINE_BY_LINE, runtime=None)
                self.assertEqual(len(out_lbl), 4)
                self.assertTrue(all(val == "session-key-ok" for val, _ in seen))
        finally:
            marker.reset(token)


if __name__ == "__main__":
    unittest.main()
