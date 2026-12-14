"""The Dubbing page's API: sources, edits, runs, results and the Workshop's limits."""

from __future__ import annotations

import base64
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from h3_app.dubbing import pipeline, session as sessions
from h3_app.dubbing.results import Player, player_folder, save_player
from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.dubbing.handlers import DubbingHandlers, DubbingServices
from h3_ui.dubbing.page import install_dubbing_page

API = "/dubbing/api"


class PageTests(unittest.TestCase):
    gpu = False

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.runtime = SimpleNamespace(outputs_dir=self.root / "outputs", output_dir=self.root / "outputs")
        env = patch.dict(os.environ, {"H3_WORKSPACE_DIR": str(self.root / "workspace")})
        env.start()
        self.addCleanup(env.stop)
        store = WorkspaceStore(self.root / "store")
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        JOBS.store = store
        self.media = self.root / "media.wav"
        self.media.write_bytes(b"media")
        self.handlers = DubbingHandlers(DubbingServices(
            lambda: self.runtime, None,
            lambda mode: [self.media] if mode == "Audio" else [],
            gpu=self.gpu,
            generation_services=(lambda: SimpleNamespace()) if self.gpu else None,
        ))
        app = FastAPI()
        install_owner_cookie(app, store)
        install_dubbing_page(app, self.handlers, gpu=self.gpu)
        self.client = TestClient(app)

    def session(self, lines, **data):
        created = sessions.create(self.runtime, self.media, video=False)
        created.data.update(data)
        created.segments = lines
        created.save()
        return created

    def wait(self, kind, session=""):
        for _ in range(100):
            run = self.client.get(f"{API}/run", params={"session": session}).json()["runs"][kind]
            if run and not run["active"]:
                return run
            time.sleep(0.05)
        self.fail(f"{kind} never finished")


class WorkshopPageTests(PageTests):
    def test_lip_sync_review_requires_valid_scores_and_a_clear_lead(self):
        from h3_app.dubbing import lip_sync_review as review

        answers = {name: {"type": "score", "score": 3.6, "confidence": 0.95} for name in review.RUBRICS}
        answers.update({name: {"type": "noul", "noul": 0.95, "confidence": 0.95} for name in review.CHECKS})
        first = {"id": "t1", "coverage": "complete", "review": review._review_result(answers, 1, 1)}
        answers["mouth_fit"]["score"] = 3.5
        second = {"id": "t2", "coverage": "complete", "review": review._review_result(answers, 1, 1)}
        self.assertIsNone(review.recommended_take([first, second]))
        answers["target_face"]["noul"] = 0.2
        second["review"] = review._review_result(answers, 1, 1)
        self.assertEqual(review.recommended_take([first, second]), "t1")
        answers["mouth_fit"]["score"] = 10
        with self.assertRaisesRegex(H3Error, "invalid take review"):
            review._review_result(answers, 1, 1)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_workshop_scores_saved_lip_sync_takes_and_preserves_selection(self):
        from h3_app.dubbing import lip_sync, lip_sync_review

        line = {"start": 0, "end": 3, "speaker": "speaker1", "source": "Hello", "translation": "Salut"}
        created = self.session([line])
        dub = self.runtime.outputs_dir / "dubbing" / "clip.mp4"
        dub.parent.mkdir(parents=True)
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=96x64:r=30000/1001:d=3",
                        "-c:v", "libx264", str(dub)], check=True)
        folder = player_folder(dub)
        cache = folder / lip_sync.WINDOW_CACHE_DIR
        cache.mkdir(parents=True)
        rate = lip_sync.FITTED_AUDIO_RATE
        speech = (0.25 * np.sin(2 * np.pi * 440 * np.arange(3 * rate) / rate)).astype(np.float32)
        np.savez(folder / "alignment.npz", **{"0": speech})
        (folder / "alignment.json").write_text(json.dumps({"lines": [line], "spoken": {"0": [0, 3]}}))
        windows = [asdict(lip_sync.LipSyncWindow("speaker1", start, start + 1, start, start + 1,
                                                start * 24, 24, 39, 0, 24, (48, 32, 12))) for start in (0, 2)]
        plan = {"revision": "reviewed", "window_version": 5, "video": dub.name, "windows": windows,
                "video_fingerprint": lip_sync.video_fingerprint(dub),
                "assignments": [{"shot_index": 0, "speaker": "speaker1", "status": "matched", "track_id": 4}],
                "turns": [{"start": 0, "end": 3, "speaker": "speaker1", "text": "Salut"}]}
        (folder / lip_sync.PLAN_FILE).write_text(json.dumps(plan))
        rendered = cache / "rendered.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=96x64:r=24:d=1",
                        "-c:v", "libx264", str(rendered)], check=True)
        takes = [{"id": f"t{number}", "number": number, "track_id": 4,
                  "windows": [{"cache_file": rendered.name, "window": window} for window in windows[:count]]}
                 for number, count in ((1, 1), (2, 2))]
        shot_key = "0:speaker1"
        lip_sync.save_lip_sync_takes(dub, {"dub": dub.name, "shots": {
            shot_key: {"active_take_id": "t1", "takes": takes},
        }})
        sessions.modify(created, lambda session: session.data.update(last_output=str(dub)))
        body = {"session": created.id, "shot_key": shot_key, "plan_revision": "reviewed", "api_key": "test-key"}

        def decide(questions, blocks, *, key, timeout):
            self.assertEqual(key, "test-key")
            self.assertIn("Salut", blocks[1]["text"])
            self.assertEqual([block["type"] for block in blocks], ["text", "text", "video", "text", "video"])
            for index, block in enumerate(blocks[2::2]):
                clip = self.root / f"probe-{index}.mp4"
                clip.write_bytes(base64.b64decode(block["data"]))
                probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(clip)])
                video, audio = json.loads(probe)["streams"]
                self.assertEqual((video["width"], video["height"], video["nb_frames"]), (960, 320, "30"))
                self.assertEqual((audio["codec_type"], audio["channels"]), ("audio", 1))
            return {name: ({"type": "score", "score": 3.8, "confidence": 0.95, "legend": question["criteria"]}
                           if question["type"] == "score" else {"type": "noul", "noul": 0.95, "confidence": 0.95})
                    for name, question in questions.items()}

        with patch.dict(os.environ, {"H3_DECISION": "1"}), patch.object(lip_sync_review.decisions, "decide", side_effect=decide) as ask:
            stale = self.client.post(f"{API}/lip-sync-score-takes", json={**body, "plan_revision": "old"})
            self.assertEqual(stale.status_code, 400)
            for _ in range(2):
                started = self.client.post(f"{API}/lip-sync-score-takes", json=body)
                self.assertEqual(started.status_code, 200, started.text)
                self.assertIsNone(self.wait("lip-sync", created.id)["error"])
            ask.assert_called_once()

        def shot_response():
            res = self.client.get(f"{API}/lip-sync-plan", params={"session": created.id})
            return res.json()["takes"]["shots"][shot_key]

        reviewed = shot_response()
        self.assertEqual(reviewed["active_take_id"], "t1")
        self.assertEqual(reviewed["recommended_take_id"], "t2")
        self.assertEqual(reviewed["takes"][0]["coverage"], "partial")
        self.assertIsNone(reviewed["takes"][0]["review"])
        self.assertEqual(reviewed["takes"][1]["review"]["metrics"]["mouth_fit"]["value"], 0.95)
        plan["windows"][1]["end"] = 2.98
        (folder / lip_sync.PLAN_FILE).write_text(json.dumps(plan))
        self.assertEqual(shot_response()["takes"][1]["coverage"], "outdated")
        plan["windows"][1]["end"] = 3
        plan["assignments"][0]["track_id"] = 5
        (folder / lip_sync.PLAN_FILE).write_text(json.dumps(plan))
        changed = shot_response()
        self.assertEqual(changed["takes"][1]["coverage"], "outdated")
        self.assertIsNone(changed["recommended_take_id"])

    def test_page_and_assets_are_served(self):
        self.assertEqual(self.client.get("/dubbing/").status_code, 200)
        self.assertEqual(self.client.get("/dubbing/app.js").headers["content-type"], "application/javascript")
        self.assertIn("export function bindPlayers", self.client.get("/dubbing/player.js").text)
        self.assertEqual(self.client.get("/dubbing/secret.py").status_code, 404)

    def test_boot_offers_only_cloud_steps_and_the_same_language(self):
        boot = self.client.get(f"{API}/boot").json()
        self.assertFalse(boot["gpu"])
        self.assertEqual(boot["same"], pipeline.SAME_LANGUAGE)
        self.assertTrue(all(p["cloud"] for p in boot["pipelines"]))
        self.assertIn("Children", boot["rewrite_styles"])

    def test_sources_are_uploads_media_or_sessions_never_other_paths(self):
        uploaded = self.client.post(f"{API}/upload", files={"file": ("talk.mp3", b"x")}).json()["source"]
        self.assertEqual((uploaded["name"], uploaded["kind"]), ("talk.mp3", "Audio"))
        refused = self.client.post(f"{API}/upload", files={"file": ("notes.txt", b"x")}).json()
        self.assertIn("isn't a video or audio file", refused["error"])
        self.assertEqual(self.client.get(f"{API}/source", params={"path": str(self.media)}).json()["source"]["name"],
                         "media.wav")
        secret = self.root / "secret.wav"
        secret.write_bytes(b"x")
        self.assertIn("Pick the source again", self.client.get(f"{API}/source", params={"path": str(secret)}).json()["error"])
        self.assertIn("Pick the source again",
                      self.client.post(f"{API}/analyze", json={"source": str(secret)}).json()["error"])

    def test_source_duration_is_reused_until_the_file_changes(self):
        def duration():
            return self.client.get(f"{API}/source", params={"path": str(self.media)}).json()["source"]["seconds"]

        with patch("h3_app.media_tools.probe_audio_seconds", side_effect=[None, 2.0, 3.0]) as probe:
            self.assertIsNone(duration())
            self.assertEqual(duration(), 2.0)
            self.assertEqual(duration(), 2.0)
            self.media.write_bytes(b"replacement")
            self.assertEqual(duration(), 3.0)
            self.assertEqual(probe.call_count, 3)

    def test_line_edits_follow_the_same_language_rule(self):
        created = self.session([
            {"start": 1, "end": 2, "speaker": "speaker1", "source": "Add three grams.", "translation": "Add three grams.",
             "dub": False}], target_language=pipeline.SAME_LANGUAGE, source_language="English")
        key = {"index": 0, "start": 1, "speaker": "speaker1", "source": "Add three grams."}
        body = {"session": created.id, "key": key, "start": "0:01.0", "end": "0:02.0", "speaker": "speaker1",
                "original": "Add three grams.", "translation": "Add two grams.", "dub": False}
        line = self.client.patch(f"{API}/line", json=body).json()["session"]["board"]["lines"][0]
        self.assertEqual((line["translation"], line["dub"], line["edited"]), ("Add two grams.", True, True))
        session = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]
        self.assertTrue(session["same"])
        self.assertEqual(session["label"], "English · edited")
        self.assertEqual(session["readiness"]["voiced"], 1)
        bad = self.client.patch(f"{API}/line", json={**body, "start": "soon"}).json()
        self.assertIn("Start and end need times", bad["error"])

    def test_switch_add_delete_and_table(self):
        created = self.session([{"start": 1, "end": 2, "speaker": "speaker1", "source": "Hi", "translation": "Salut"}])
        off = self.client.post(f"{API}/line/dub", json={"session": created.id, "line": 0, "dub": False}).json()
        self.assertFalse(off["session"]["board"]["lines"][0]["dub"])
        added = self.client.post(f"{API}/line/add", json={"session": created.id, "focus": 0}).json()
        self.assertEqual(len(added["session"]["board"]["lines"]), 2)
        self.assertEqual(added["focus"], 1)
        removed = self.client.post(f"{API}/line/delete", json={"session": created.id, "focus": 1}).json()
        self.assertEqual(len(removed["session"]["board"]["lines"]), 1)
        rows = [[1, "0:01.0", "0:02.0", "speaker1", "Hi", "Bonjour", True]]
        table = self.client.put(f"{API}/lines", json={"session": created.id, "rows": rows}).json()
        self.assertEqual(table["session"]["board"]["lines"][0]["translation"], "Bonjour")

    def test_lite_line_and_board_patches(self):
        created = self.session([
            {"start": 1, "end": 2, "speaker": "speaker1", "source": "Hi", "translation": "Salut"},
            {"start": 3, "end": 4, "speaker": "speaker2", "source": "Bye", "translation": "Au revoir"},
        ])
        key = {"index": 0, "start": 1, "speaker": "speaker1", "source": "Hi"}
        # In-place single-line edit returns a lightweight single-line patch without full session.
        patched = self.client.patch(f"{API}/line", json={
            "session": created.id, "key": key, "start": "0:01.0", "end": "0:02.0",
            "speaker": "speaker1", "original": "Hi", "translation": "Bonjour", "dub": True, "lite": True,
        }).json()
        self.assertTrue(patched["lite"])
        self.assertEqual(patched["patch"], "line")
        self.assertEqual(patched["index"], 0)
        self.assertEqual(patched["line"]["translation"], "Bonjour")
        self.assertNotIn("session", patched)

        # Toggling dub also returns a single-line patch.
        toggled = self.client.post(f"{API}/line/dub", json={
            "session": created.id, "rev": patched["rev"], "line": 0, "dub": False, "lite": True,
        }).json()
        self.assertEqual(toggled["patch"], "line")
        self.assertFalse(toggled["line"]["dub"])
        self.assertIn("off", toggled["line"]["flags"])

        # Reordering across another line returns a board patch with updated focus.
        moved = self.client.patch(f"{API}/line", json={
            "session": created.id, "key": key, "start": "0:05.0", "end": "0:06.0",
            "speaker": "speaker1", "original": "Hi", "translation": "Bonjour", "dub": True, "lite": True,
        }).json()
        self.assertEqual(moved["patch"], "board")
        self.assertEqual(moved["focus"], 1)
        self.assertEqual(len(moved["board"]["lines"]), 2)

        # Custom table row addition inserts one line via line/add without uploading the whole table.
        added = self.client.post(f"{API}/line/add", json={
            "session": created.id, "rev": moved["board"]["rev"], "lite": True,
            "line": {"start": "0:04.0", "end": "0:04.8", "speaker": "speaker2",
                     "original": "Wait", "translation": "Attends", "dub": True},
        }).json()
        self.assertEqual(added["patch"], "board")
        self.assertEqual(added["focus"], 1)
        self.assertEqual(added["board"]["lines"][1]["translation"], "Attends")

    def test_line_voice_override_library_upload_and_priority(self):
        from h3_app.audio import speakers as voice_library

        speaker_clip = self.root / "speaker_preset.wav"
        speaker_clip.write_bytes(b"RIFFspeaker")
        line_clip = self.root / "line_preset.wav"
        line_clip.write_bytes(b"RIFFlinepreset")
        speaker_preset = voice_library.save_speaker(
            "SpeakerVoice", speaker_clip, "Default speaker voice text.", self.runtime,
        )
        line_preset = voice_library.save_speaker(
            "LineLibVoice", line_clip, "Line override voice text.", self.runtime,
        )
        created = self.session([
            {"start": 0.0, "end": 2.0, "speaker": "speaker1", "source": "One", "translation": "Un"},
            {"start": 2.5, "end": 4.5, "speaker": "speaker1", "source": "Two", "translation": "Deux"},
            {"start": 5.0, "end": 7.0, "speaker": "speaker1", "source": "Three", "translation": "Trois"},
        ], pipeline=pipeline.PIPELINE_NEMOTRON)
        # Set speaker-level voice setting for speaker1.
        pipeline.set_speaker(self.runtime, created.id, "speaker1", voice=speaker_preset.key, volume=100.0)

        # 1. Assign a Voice Library override to line 0.
        key0 = {"index": 0, "start": 0.0, "speaker": "speaker1", "source": "One"}
        res0 = self.client.patch(f"{API}/line", json={
            "session": created.id, "key": key0, "start": "0:00.0", "end": "0:02.0",
            "speaker": "speaker1", "original": "One", "translation": "Un", "dub": True,
            "voice": {"kind": "library", "key": line_preset.key}, "lite": True,
        }).json()
        self.assertEqual(res0["patch"], "line")
        self.assertEqual(res0["line"]["voice"]["kind"], "library")
        self.assertEqual(res0["line"]["voice_label"], "LineLibVoice")
        # Audition endpoint serves the library voice clip.
        sample0 = self.client.get(f"{API}/line-voice", params={"session": created.id, "line": 0})
        self.assertEqual(sample0.status_code, 200)
        self.assertEqual(sample0.content, b"RIFFlinepreset")

        # 2. Upload a custom audio clip for line 1.
        key1 = {"index": 1, "start": 2.5, "speaker": "speaker1", "source": "Two"}
        bad_upload = self.client.post(
            f"{API}/line/voice-upload",
            data={"session": created.id, "key": json.dumps(key1), "lite": "true"},
            files={"file": ("not_audio.txt", b"hello")},
        )
        self.assertEqual(bad_upload.status_code, 400)

        up1 = self.client.post(
            f"{API}/line/voice-upload",
            data={"session": created.id, "key": json.dumps(key1), "transcript": "Custom ref words", "lite": "true"},
            files={"file": ("my_actor.wav", b"RIFFcustomupload")},
        )
        self.assertEqual(up1.status_code, 200, up1.text)
        up1_data = up1.json()
        self.assertEqual(up1_data["patch"], "line")
        self.assertEqual(up1_data["line"]["voice"]["kind"], "upload")
        self.assertEqual(up1_data["line"]["voice"]["name"], "my_actor.wav")
        self.assertEqual(up1_data["line"]["voice"]["transcript"], "Custom ref words")
        sample1 = self.client.get(f"{API}/line-voice", params={"session": created.id, "line": 1})
        self.assertEqual(sample1.status_code, 200)
        self.assertEqual(sample1.content, b"RIFFcustomupload")

        # Path traversal in upload voice field is rejected.
        bad_path = self.client.patch(f"{API}/line", json={
            "session": created.id, "key": key1, "start": "0:02.5", "end": "0:04.5",
            "speaker": "speaker1", "original": "Two", "translation": "Deux", "dub": True,
            "voice": {"kind": "upload", "file": "../session.json", "name": "evil.wav"},
        })
        self.assertEqual(bad_path.status_code, 400)

        # 3. Verify priority in pipeline._plan across voice modes:
        # line 0 -> LineLibVoice, line 1 -> uploaded clip, line 2 -> SpeakerVoice.
        from h3_app.dubbing import voices as dub_voices

        loaded = sessions.load(self.runtime, created.id)
        for mode in (dub_voices.VOICE_LINE, dub_voices.VOICE_SPEAKER, dub_voices.VOICE_NEAREST):
            planned = pipeline._plan(loaded, [0, 1, 2], mode, self.runtime)
            self.assertEqual(planned[0].reference, line_preset.audio)
            self.assertEqual(planned[0].transcript, "Line override voice text.")
            self.assertEqual(planned[1].reference.read_bytes(), b"RIFFcustomupload")
            self.assertEqual(planned[1].transcript, "Custom ref words")
            self.assertFalse(pipeline._is_session_reference(loaded, planned[1].reference))
            self.assertEqual(planned[2].reference, speaker_preset.audio)
            self.assertEqual(planned[2].transcript, "Default speaker voice text.")

        # 4. Readiness reports 2 voice overrides; clearing line 0 reverts it to speaker settings.
        sess_payload = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]
        self.assertEqual(sess_payload["readiness"]["voice_overrides"], 2)
        self.assertTrue(any(k == line_preset.key for _lbl, k in sess_payload["voices"]))

        cleared = self.client.patch(f"{API}/line", json={
            "session": created.id, "key": key0, "start": "0:00.0", "end": "0:02.0",
            "speaker": "speaker1", "original": "One", "translation": "Un", "dub": True,
            "voice": None, "lite": True,
        }).json()
        self.assertIsNone(cleared["line"]["voice"])
        reloaded = sessions.load(self.runtime, created.id)
        planned_after = pipeline._plan(reloaded, [0], dub_voices.VOICE_SPEAKER, self.runtime)
        self.assertEqual(planned_after[0].reference, speaker_preset.audio)

    def test_combining_picked_lines(self):
        created = self.session([
            {"start": 1, "end": 2, "speaker": "speaker1", "source": "赫恩篇", "translation": "Horn story"},
            {"start": 3, "end": 4.3, "speaker": "speaker1", "source": "盗版危机", "translation": "Piracy crisis",
             "dub": False},
            {"start": 5, "end": 6, "speaker": "speaker1", "source": "第三集", "translation": ""},
            {"start": 8, "end": 9, "speaker": "speaker2", "source": "Hi", "translation": "Salut"}])
        merged = self.client.post(f"{API}/line/merge", json={"session": created.id, "picked": [2, 0, 1]}).json()
        lines = merged["session"]["board"]["lines"]
        self.assertEqual(len(lines), 2)
        self.assertEqual(merged["focus"], 0)
        self.assertEqual((lines[0]["s"], lines[0]["e"], lines[0]["source"], lines[0]["translation"], lines[0]["dub"]),
                         (1, 6, "赫恩篇盗版危机第三集", "Horn story Piracy crisis", True))
        self.assertIn("Combined 3 lines", merged["status"])
        other = self.client.post(f"{API}/line/merge", json={"session": created.id, "picked": [0, 1]}).json()
        self.assertIn("one speaker", other["error"])
        # Manual combine across mislabelled speakers succeeds with relabel=True and keeps the longer-heard speaker
        cross = self.client.post(f"{API}/line/merge", json={
            "session": created.id, "picked": [0, 1], "relabel": True,
        }).json()
        self.assertEqual(len(cross["session"]["board"]["lines"]), 1)
        self.assertEqual(cross["session"]["board"]["lines"][0]["speakerId"], "speaker1")
        self.assertEqual(cross["session"]["board"]["lines"][0]["translation"], "Horn story Piracy crisis Salut")
        self.assertIn("Combined 2 lines", cross["status"])
        self.assertIn("two or more", self.client.post(f"{API}/line/merge",
                                                      json={"session": created.id, "picked": [0]}).json()["error"])

    def test_runs_report_progress_and_open_the_analyzed_session(self):
        analyzed = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hi", "translation": "Salut"}])

        def analyze(*values):
            # Rewrite and the Gemini prompt options reach the handler, with MOSS options omitted.
            self.assertEqual(values[-5:], (True, False, True, "", ""))
            yield None, None, None, "Transcribing with Gemini", None
            yield analyzed.id, {}, [], "Found 1 line(s).", None

        with patch.object(self.handlers, "analyze_source", analyze):
            started = self.client.post(f"{API}/analyze", json={"source": str(self.media), "rewrite": True,
                                                               "readings": True,
                                                               "target_language": pipeline.SAME_LANGUAGE}).json()
            self.assertEqual(started["run"]["task"], "analyze")
            run = self.wait("analyze")
        self.assertEqual((run["session"], run["status"], run["error"]), (analyzed.id, "Found 1 line(s).", None))

        def failing(*values):
            yield None, None, None, "**Error:** Gemini said no.", None

        with patch.object(self.handlers, "analyze_source", failing):
            self.client.post(f"{API}/analyze", json={"source": str(self.media)})
            self.assertEqual(self.wait("analyze")["error"], "Gemini said no.")

    def test_analysis_advances_only_the_attached_project(self):
        saved = self.client.post(f"{API}/project/save", json={"name": "Example", "source": str(self.media)}).json()
        project = saved["project"]
        for attempt, expected in enumerate(("Example", "Example", None)):
            if attempt == 2:
                # Another browser still holds the original selection.
                project = saved["project"]
            analyzed = self.session([])
            with patch.object(pipeline, "analyze", return_value=iter([pipeline.Analysis(analyzed, "Done.")])):
                self.client.post(f"{API}/analyze", json={"source": str(self.media), "project": project,
                                                         "pipeline": pipeline.PIPELINE_MANUAL})
                run = self.wait("analyze")
            self.assertEqual((run["project"], run["session"], run["error"]), (expected, analyzed.id, None))
            if expected:
                project = {"name": run["project"], "session": run["session"]}

    def test_analysis_of_the_saved_project_source_recovers_its_context(self):
        saved = self.client.post(f"{API}/project/save", json={"name": "Interview", "source": str(self.media)}).json()
        source = saved["session"]["source"]["path"]
        analyzed = self.session([{"start": 0, "end": 1, "source": "Hi", "translation": "Bonjour"}])
        with patch.object(pipeline, "analyze", return_value=iter([pipeline.Analysis(analyzed, "Done.")])):
            self.client.post(f"{API}/analyze", json={"source": source, "pipeline": pipeline.PIPELINE_MANUAL})
            run = self.wait("analyze")
        self.assertEqual((run["project"], run["session"], run["error"]), ("Interview", analyzed.id, None))
        stale = self.client.post(f"{API}/project/save", json={
            "name": "Interview", "session": saved["session"]["id"], "expected_session": saved["session"]["id"],
            "settings": {"target_language": "Japanese"},
        })
        self.assertEqual(stale.status_code, 400)
        self.assertIn("changed", stale.json()["error"])
        loaded = self.client.post(f"{API}/project/load", json={"name": "Interview"}).json()
        self.assertEqual(loaded["session"]["id"], analyzed.id)
        self.assertEqual(loaded["session"]["board"]["lines"][0]["translation"], "Bonjour")

    def test_patch_project_settings_updates_only_settings_and_checks_session(self):
        saved = self.client.post(f"{API}/project/save", json={
            "name": "SettingsTest", "source": str(self.media), "settings": {"target_language": "French"},
        }).json()
        session_id = saved["session"]["id"]
        res = self.client.patch(f"{API}/project/settings", json={
            "name": "SettingsTest",
            "expected_session": session_id,
            "settings": {"target_language": "Japanese", "notes": "Keep names", "unknown_key": "ignored"},
        })
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["project"], {"name": "SettingsTest", "session": session_id})
        self.assertEqual(body["settings"], {"target_language": "Japanese", "notes": "Keep names"})
        loaded = self.client.post(f"{API}/project/load", json={"name": "SettingsTest"}).json()
        self.assertEqual(loaded["session"]["id"], session_id)
        self.assertEqual(loaded["settings"]["target_language"], "Japanese")
        self.assertEqual(loaded["settings"]["notes"], "Keep names")
        stale = self.client.patch(f"{API}/project/settings", json={
            "name": "SettingsTest",
            "expected_session": "wrong-session",
            "settings": {"target_language": "German"},
        })
        self.assertEqual(stale.status_code, 400)
        self.assertIn("changed", stale.json()["error"])

    def test_prepared_audio_download_with_unicode_filename(self):
        speech = self.root / "日本語-speech.mp3"
        speech.write_bytes(b"vocals")
        def prepare(*values):
            yield str(speech), "Ready."

        with patch.object(self.handlers, "prepare_speech", prepare):
            self.client.post(f"{API}/prepare-audio", json={"source": str(self.media)})
            run = self.wait("analyze")
        self.assertIsNone(run["error"])
        download = self.client.get(f"{API}/run-file", params={"id": run["id"]})
        self.assertEqual(download.content, b"vocals")
        self.assertIn("filename*=utf-8''", download.headers["content-disposition"])

    def test_studio_only_steps_say_where_to_go(self):
        import json as _json
        from h3_app.dubbing.lip_sync import PLAN_FILE

        created = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hi", "translation": "Salut"}])
        for path, body in (("preview", {"session": created.id, "line": 0}), ("dub", {"session": created.id}),
                           ("align", {"session": created.id})):
            self.assertIn("Studio", self.client.post(f"{API}/{path}", json=body).json()["error"])

        out_dir = self.runtime.outputs_dir / "dubbing"
        out_dir.mkdir(parents=True)
        dub_video = out_dir / "workshop.mp4"
        dub_video.write_bytes(b"mp4-dub")
        folder = player_folder(dub_video)
        folder.mkdir(parents=True)
        lines = [{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hi", "translation": "Salut"}]
        spoken = {"0": [0, 1]}
        (folder / "alignment.json").write_text(_json.dumps({"lines": lines, "spoken": spoken}), encoding="utf-8")
        (folder / "alignment.npz").write_bytes(b"npz")
        plan = {
            "video": dub_video.name,
            "revision": "imported-rev",
            "backend": "yolo-motion",
            "duration": 1.0,
            "cuts": [],
            "width": 160,
            "height": 120,
            "fps": 24.0,
            "window_version": 5,
            "windows_count": 0,
            "windows": [],
            "shots": [{"index": 0, "start": 0.0, "end": 1.0, "tracks": [{"track_id": 2, "box": [0.1, 0.1, 0.3, 0.4], "obs": [[0.5, 0.1, 0.1, 0.3, 0.4, 0.8]]}]}],
            "assignments": [{"shot_index": 0, "speaker": "speaker1", "status": "uncertain", "track_id": None, "face_center": None, "reference_time": 0.5, "source": "none", "confidence": 0.0, "reason": ""}],
            "turns": [{"start": 0.0, "end": 1.0, "speaker": "speaker1", "text": "Salut"}],
        }
        (folder / PLAN_FILE).write_text(_json.dumps(plan), encoding="utf-8")
        sessions.modify(created, lambda current: current.data.update(last_output=str(dub_video)))

        for endpoint in ("lip-sync-detect", "lip-sync"):
            refused = self.client.post(f"{API}/{endpoint}", json={"session": created.id})
            self.assertEqual(refused.status_code, 400)
            self.assertIn("Studio", refused.json()["error"])
        self.assertEqual(self.client.get(f"{API}/lip-sync-plan", params={"session": created.id}).json()["plan"]["revision"],
                         "imported-rev")

    def test_prompts_by_hand(self):
        created = self.session([{"start": 0, "end": 1.5, "speaker": "speaker1", "source": "Hello there.",
                                 "translation": "Hello there.", "dub": False}],
                               target_language=pipeline.SAME_LANGUAGE, source_language="English")
        prompt = self.client.post(f"{API}/source-prompt", json={"target_language": pipeline.SAME_LANGUAGE,
                                                                "translate": True}).json()["prompt"]
        self.assertIn("without translating it", prompt)
        self.assertIn("attached audio or video", prompt)
        self.assertIn('For an audio-only attachment, omit "visual_speaker"', prompt)
        self.assertIn('"face_center": [x, y]', prompt)
        copied = self.client.post(f"{API}/lines-prompt", json={"session": created.id, "picked": [],
                                                               "target_language": pipeline.SAME_LANGUAGE,
                                                               "style": "Children"}).json()
        self.assertIn("Rewrite each line", copied["prompt"])
        applied = self.client.post(f"{API}/lines-reply", json={"session": created.id, "request": copied["request"],
                                                              "reply": '["Hi, friends."]'}).json()
        line = applied["session"]["board"]["lines"][0]
        self.assertEqual((line["translation"], line["dub"]), ("Hi, friends.", True))
        plan = self.client.post(f"{API}/plan", json={"target_language": pipeline.SAME_LANGUAGE, "rewrite": True,
                                                     "rewrite_style": "Teens", "pipeline": pipeline.PIPELINE_GEMINI,
                                                     "translator": pipeline.TRANSLATOR_GEMINI}).json()["steps"]
        self.assertEqual([step["title"] for step in plan][-1], "Rewrite for Teens")

    def test_result_files_and_share_links(self):
        created = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hi", "translation": "Salut"}])
        folder = self.runtime.outputs_dir / "dubbing"
        folder.mkdir(parents=True)
        output = folder / "日本語.mp3"
        output.write_bytes(b"mix")
        (folder / "日本語.french.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nSalut\n", encoding="utf-8")
        tracks = player_folder(output)
        tracks.mkdir(parents=True)
        dub, original = tracks / "dub.mp3", tracks / "original.mp3"
        dub.write_bytes(b"dub")
        original.write_bytes(b"original")
        cue = {"start": 0, "end": 1, "shown_start": 0, "shown_end": 1, "speaker": "speaker1", "source": "Hi",
               "translation": "Salut", "translation_spoken": True, "line_number": 1, "take_problem": "",
               "source_words": [], "translation_words": []}
        save_player(tracks, Player(None, dub, original, None, 1, [cue], "French", "English"))
        sessions.modify(created, lambda current: current.data.update(last_output=str(output)))
        result = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]["result"]
        self.assertIn("h3-dub-player", result["html"])
        self.client.post(f"{API}/project/save", json={"name": "Interview", "session": created.id})
        with patch("h3_ui.dubbing.page.player_html", side_effect=AssertionError("Rendered the deferred player")):
            reopened = self.client.post(f"{API}/project/load", json={"name": "Interview", "include_player": False})
            self.assertEqual(reopened.status_code, 200)
            self.assertEqual(reopened.json()["session"]["result"], {**result, "html": None})
            restored = self.client.get(f"{API}/session", params={"id": created.id, "include_player": False})
            self.assertEqual(restored.json()["session"]["result"], {**result, "html": None})
        player = self.client.get(f"{API}/result-player", params={"session": created.id})
        self.assertEqual(player.json(), {"html": result["html"]})
        self.assertEqual([f["name"] for f in result["files"]], ["日本語.mp3", "日本語.french.srt"])
        self.assertFalse(result["separated"])
        self.assertEqual(self.client.get(f"{API}/track", params={"session": created.id, "name": "dub"}).content, b"dub")
        self.assertEqual(self.client.get(f"{API}/track", params={"session": created.id, "name": "secrets"}).status_code, 404)
        download = self.client.get(f"{API}/output", params={"session": created.id, "name": output.name})
        self.assertEqual(download.content, b"mix")
        self.assertIn("filename*=utf-8''", download.headers["content-disposition"])
        self.assertEqual(self.client.get(f"{API}/output", params={"session": created.id, "name": "../x"}).status_code, 404)
        shared = self.client.post(f"{API}/share", json={"session": created.id}).json()["session"]
        self.assertIn("/dub-share/", shared["share"])
        stopped = self.client.delete(f"{API}/share", params={"session": created.id}).json()["session"]
        self.assertIsNone(stopped["share"])


class StudioPageTests(PageTests):
    gpu = True

    def test_overlap_reference_mode_follows_the_session_transcriber(self):
        rows = [{"start": 0, "end": 3, "speaker": "speaker1", "source": "Hello there."}]
        for transcriber, supported in ((pipeline.PIPELINE_NEMOTRON, True), (pipeline.PIPELINE_GEMINI, True),
                                       (pipeline.PIPELINE_GEMINI_TRANSCRIBE, True), (pipeline.PIPELINE_MAI, True),
                                       (pipeline.PIPELINE_MANUAL, True), (pipeline.PIPELINE_MOSS, False)):
            with self.subTest(transcriber=transcriber):
                created = self.session(rows, pipeline=transcriber, transcript={"segments": rows})
                saved = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]
                self.assertEqual(pipeline.VOICE_OVERLAP in saved["voice_modes"], supported)
                self.assertEqual(saved["voice_default"], pipeline.default_voice_mode(transcriber))

    def test_subtitle_export_forwards_the_selected_picture(self):
        created = self.session([])
        folder = self.runtime.outputs_dir / "dubbing"
        folder.mkdir(parents=True)
        video = folder / "finished.mp4"
        subtitles = folder / "finished.french.srt"
        for path in (video, subtitles, folder / "finished.lipsync.mp4"):
            path.touch()
        sessions.modify(created, lambda current: current.data.update(last_output=str(video)))
        body = {"session": created.id, "subtitles": "both"}

        with patch.object(self.handlers, "export_subtitles", return_value=iter(())) as export:
            bad = self.client.post(f"{API}/export", json={**body, "picture": "elsewhere.mp4"}).json()
            self.assertIn("Choose which picture", bad["error"])
            export.assert_not_called()

        for selection, lip_sync in (({}, False), ({"picture": "original"}, False), ({"picture": "lipsync"}, True)):
            with self.subTest(selection=selection), patch.object(self.handlers, "export_subtitles") as export:
                export.return_value = iter([(str(video), "Done")])
                response = self.client.post(f"{API}/export", json={**body, **selection})
                self.assertEqual(response.status_code, 200)
                self.wait("export", created.id)
                export.assert_called_once_with({"video": str(video), "subtitles": str(subtitles),
                                                "mode": "both", "lip_sync": lip_sync})

    def test_analysis_page_offers_and_forwards_moss_backend_and_model(self):
        boot = self.client.get(f"{API}/boot").json()
        self.assertEqual(boot["moss_pipeline"], pipeline.PIPELINE_MOSS)
        self.assertIn({"key": "python", "label": "Python"}, boot["moss_backends"])
        self.assertIn("moss_backend", boot["project_keys"])
        self.assertEqual(boot["default_moss_model"], "official")
        self.assertIn({"key": "ja-nsfw", "label": "Japanese (JA-NSFW)"}, boot["moss_models"])
        self.assertIn("moss_model", boot["project_keys"])

        def analyze(*values):
            self.assertEqual((values[4], *values[-2:]), (pipeline.PIPELINE_MOSS, "python", "ja-nsfw"))
            yield None, None, None, "Finding speakers and transcribing with MOSS", None

        with patch.object(self.handlers, "analyze_source", analyze):
            self.client.post(f"{API}/analyze", json={"source": str(self.media), "pipeline": pipeline.PIPELINE_MOSS,
                                                     "moss_backend": "python",
                                                     "moss_model": "ja-nsfw"}).raise_for_status()
            self.assertIsNone(self.wait("analyze")["error"])

    def test_studio_shares_from_workshop_only(self):
        created = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hi", "translation": "Salut"}])
        self.assertIn("Workshop", self.client.post(f"{API}/share", json={"session": created.id}).json()["error"])
        self.assertTrue(self.client.get(f"{API}/boot").json()["gpu"])

    def test_preview_needs_a_line_of_the_session(self):
        created = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hi", "translation": "Salut"}])
        self.assertIn("Pick a line", self.client.post(f"{API}/preview", json={"session": created.id, "line": 5}).json()["error"])

    def test_new_takes_passes_all_selected_lines_to_the_handler(self):
        created = self.session([
            {"start": i, "end": i + 1, "source": f"Line {i}", "translation": f"Text {i}"}
            for i in range(3)])
        calls = []

        def generate(session_id, numbers, *settings):
            calls.append((session_id, numbers))
            yield None, "Fresh takes ready."

        with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                patch("h3_ui.dubbing.page.run_job", lambda run, owner, session, family, values, callback: callback(*values)), \
                patch.object(self.handlers, "preview_new_take", generate):
            response = self.client.post(f"{API}/preview", json={"session": created.id, "fresh": True,
                                                                 "lines": [2, 0, 2]})
            self.assertEqual(response.status_code, 200)
            self.assertIsNone(self.wait("lines", created.id)["error"])
        self.assertEqual(calls, [(created.id, "1,3")])
        for invalid in ([], [True], [3], "1,3"):
            response = self.client.post(f"{API}/preview", json={"session": created.id, "fresh": True,
                                                                 "lines": invalid})
            self.assertIn("Pick a line", response.json()["error"])

    def test_interrupt_with_nothing_running(self):
        self.assertEqual(self.client.post(f"{API}/interrupt", json={"kind": "dub", "session": "x"}).json()["message"],
                         "Nothing is running.")
        self.assertIn("Unknown step", self.client.post(f"{API}/interrupt", json={"kind": "other"}).json()["error"])

    def test_one_click_lip_sync_and_optional_shot_overrides(self):
        import json as _json
        from h3_app.dubbing.lip_sync import PLAN_FILE, REPORT_FILE
        from h3_app.dubbing.results import player_folder

        created = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hi", "translation": "Salut"}])
        out_dir = self.runtime.outputs_dir / "dubbing"
        out_dir.mkdir(parents=True)
        dub_video = out_dir / "clip.mp4"
        dub_video.write_bytes(b"mp4-dub")
        folder = player_folder(dub_video)
        folder.mkdir(parents=True)
        (folder / "alignment.json").write_text("{}", encoding="utf-8")
        (folder / "alignment.npz").write_bytes(b"npz")
        sessions.modify(created, lambda current: current.data.update(last_output=str(dub_video)))

        self.assertTrue(self.client.get(f"{API}/boot").json()["lip_sync"])
        initial = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]["result"]["lip_sync"]
        self.assertTrue(initial["ready"])
        self.assertIsNone(initial["output"])

        from threading import Event
        entered, release = Event(), Event()
        calls = []

        def fake_render(*, dub, manual_overrides, reviewed_plan, **_kwargs):
            self.assertEqual(dub, dub_video)
            if _kwargs.get("gemini_api_key") == "session-test-key":
                entered.set()
                self.assertTrue(release.wait(5))
            calls.append((manual_overrides, reviewed_plan["revision"] if reviewed_plan else None))
            out = dub_video.with_name("clip.lipsync.mp4")
            out.write_bytes(b"mp4-lipsync")
            (folder / REPORT_FILE).write_text(_json.dumps({
                "output": out.name, "backend": "lr-asd", "total_windows": 2,
                "cached_windows": 1 if manual_overrides else 0, "rendered_windows": 1 if manual_overrides else 2,
                "uncertain_count": 0 if manual_overrides else 1,
                "assignments": [] if manual_overrides else [{
                    "shot_index": 0, "speaker": "speaker1", "status": "uncertain",
                    "track_id": None, "face_center": None, "reference_time": 0.5,
                    "source": "lr-asd", "confidence": 0.3, "reason": "Ambiguous match.",
                }],
            }), encoding="utf-8")
            yield out

        def run_job(_run, _owner, _session, _family, values, callback):
            return callback(*_json.loads(_json.dumps(values)))

        with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                patch("h3_ui.dubbing.page.run_job", run_job), \
                patch("h3_ui.dubbing.handlers.render_dub_lip_sync", fake_render):
            res = self.client.post(f"{API}/lip-sync", json={"session": created.id, "api_key": "session-test-key"})
            self.assertEqual(res.status_code, 200)
            try:
                self.assertTrue(entered.wait(5))
                for endpoint in ("lip-sync-overrides", "lip-sync-detect"):
                    rejected = self.client.post(f"{API}/{endpoint}", json={"session": created.id})
                    self.assertIn("current lip-sync operation", rejected.json()["error"])
            finally:
                release.set()
            done = self.wait("lip-sync", created.id)
            self.assertIsNone(done["error"])
            self.assertEqual(done["file"], "clip.lipsync.mp4")

            after = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]["result"]["lip_sync"]
            self.assertEqual(after["output"]["name"], "clip.lipsync.mp4")
            self.assertEqual(after["report"]["uncertain_count"], 1)

            # Serve lip-synced output both inline and as download.
            dl = self.client.get(f"{API}/output", params={"session": created.id, "name": "clip.lipsync.mp4"})
            self.assertEqual(dl.content, b"mp4-lipsync")
            self.assertIn("content-disposition", dl.headers)
            inline = self.client.get(f"{API}/output", params={"session": created.id, "name": "clip.lipsync.mp4", "inline": "true"})
            self.assertEqual(inline.content, b"mp4-lipsync")
            self.assertNotIn("content-disposition", inline.headers)

            # Apply an optional shot override.
            res2 = self.client.post(f"{API}/lip-sync", json={
                "session": created.id,
                "overrides": [{"shot_index": 0, "speaker": "speaker1", "track_id": 1}],
            })
            self.assertEqual(res2.status_code, 200)
            self.assertIsNone(self.wait("lip-sync", created.id)["error"])

            target = {"session": created.id, "video": initial["video"], "video_version": initial["video_version"]}
            (folder / PLAN_FILE).write_text(_json.dumps({"video": dub_video.name, "revision": "reviewed"}), encoding="utf-8")
            stale = self.client.post(f"{API}/lip-sync", json={**target, "plan_revision": "old"})
            self.assertEqual(stale.status_code, 400)
            confirmed = self.client.post(f"{API}/lip-sync", json={**target, "plan_revision": "reviewed"})
            self.assertEqual(confirmed.status_code, 200)
            self.assertIsNone(self.wait("lip-sync", created.id)["error"])

            new_dub = out_dir / "new-dub.mp4"
            new_dub.write_bytes(b"new-mp4")
            sessions.modify(created, lambda current: current.data.update(last_output=str(new_dub)))
            for action in ("lip-sync-overrides", "lip-sync-detect", "lip-sync"):
                response = self.client.post(f"{API}/{action}", json={**target, "plan_revision": "reviewed"})
                self.assertEqual(response.status_code, 400)
                self.assertIn("dub changed", response.json()["error"])
            self.assertEqual(self.client.get(f"{API}/lip-sync-plan", params=target).status_code, 400)

        self.assertEqual(calls, [
            (None, None),
            ({(0, "speaker1"): 1}, None),
            (None, "reviewed"),
        ])

    def test_lip_sync_endpoint_validates_and_forwards_face_size_range(self):
        import json as _json
        from h3_app.dubbing.lip_sync import PLAN_FILE
        from h3_app.dubbing.results import player_folder

        created = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hi", "translation": "Salut"}])
        out_dir = self.runtime.outputs_dir / "dubbing"
        out_dir.mkdir(parents=True)
        dub_video = out_dir / "clip.mp4"
        dub_video.write_bytes(b"mp4")
        folder = player_folder(dub_video)
        folder.mkdir(parents=True)
        (folder / "alignment.json").write_text("{}", encoding="utf-8")
        (folder / "alignment.npz").write_bytes(b"npz")
        sessions.modify(created, lambda current: current.data.update(last_output=str(dub_video)))

        initial = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]["result"]["lip_sync"]
        target = {"session": created.id, "video": initial["video"], "video_version": initial["video_version"]}

        # Invalid face size ranges fail fast at the API layer.
        for payload in (
            {**target, "min_face_size": 0.6, "max_face_size": 0.3},
            {**target, "min_face_size": -0.1, "max_face_size": 0.5},
            {**target, "min_face_size": 0.1, "max_face_size": 1.2},
        ):
            bad = self.client.post(f"{API}/lip-sync", json=payload)
            self.assertEqual(bad.status_code, 400)

        (folder / PLAN_FILE).write_text(_json.dumps({
            "video": dub_video.name,
            "revision": "sized-plan",
            "windows_count": 2,
            "windows": [
                {
                    "speaker": "speaker1", "start": 0.0, "end": 0.5, "active_start": 0.1, "active_end": 0.4,
                    "first_frame": 0, "source_frames": 12, "render_frames": 22,
                    "active_start_frame": 2, "active_end_frame": 10,
                    "face_target": [100, 100, 5], "shot_index": 0, "face_size": 0.05, "manual": False,
                },
                {
                    "speaker": "speaker2", "start": 0.5, "end": 1.0, "active_start": 0.6, "active_end": 0.9,
                    "first_frame": 12, "source_frames": 12, "render_frames": 22,
                    "active_start_frame": 2, "active_end_frame": 10,
                    "face_target": [300, 200, 5], "shot_index": 1, "face_size": 0.30, "manual": False,
                },
            ],
        }), encoding="utf-8")

        # Range excluding all auto windows is rejected cleanly before queuing a job.
        empty = self.client.post(f"{API}/lip-sync", json={
            **target, "plan_revision": "sized-plan", "min_face_size": 0.40, "max_face_size": 0.90,
        })
        self.assertEqual(empty.status_code, 400)
        self.assertIn("face size range", empty.json()["error"])

        received: list[tuple[float | None, float | None]] = []

        def fake_render(*, min_face_size=None, max_face_size=None, **_kwargs):
            received.append((min_face_size, max_face_size))
            out = dub_video.with_name("clip.lipsync.mp4")
            out.write_bytes(b"mp4-lipsync")
            yield out

        def run_job(_run, _owner, _session, _family, values, callback):
            return callback(*_json.loads(_json.dumps(values)))

        with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                patch("h3_ui.dubbing.page.run_job", run_job), \
                patch("h3_ui.dubbing.handlers.render_dub_lip_sync", fake_render):
            ok = self.client.post(f"{API}/lip-sync", json={
                **target, "plan_revision": "sized-plan", "min_face_size": 0.10, "max_face_size": 0.80,
            })
            self.assertEqual(ok.status_code, 200)
            self.assertIsNone(self.wait("lip-sync", created.id)["error"])

            # A manual window outside the range still satisfies the pre-check and forwards the range.
            (folder / PLAN_FILE).write_text(_json.dumps({
                "video": dub_video.name,
                "revision": "manual-plan",
                "windows_count": 1,
                "windows": [{
                    "speaker": "speaker1", "start": 0.0, "end": 0.5, "active_start": 0.1, "active_end": 0.4,
                    "first_frame": 0, "source_frames": 12, "render_frames": 22,
                    "active_start_frame": 2, "active_end_frame": 10,
                    "face_target": [100, 100, 5], "shot_index": 0, "face_size": 0.05, "manual": True,
                }],
            }), encoding="utf-8")
            manual_ok = self.client.post(f"{API}/lip-sync", json={
                **target, "plan_revision": "manual-plan", "min_face_size": 0.40, "max_face_size": 0.90,
            })
            self.assertEqual(manual_ok.status_code, 200)
            self.assertIsNone(self.wait("lip-sync", created.id)["error"])

        self.assertEqual(received, [(0.1, 0.8), (0.4, 0.9)])

    def test_lip_sync_endpoint_validates_and_forwards_engine_options(self):
        import json as _json
        from h3_app.dubbing.results import player_folder

        created = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hi", "translation": "Salut"}])
        out_dir = self.runtime.outputs_dir / "dubbing"
        out_dir.mkdir(parents=True)
        dub_video = out_dir / "clip.mp4"
        dub_video.write_bytes(b"mp4")
        folder = player_folder(dub_video)
        folder.mkdir(parents=True)
        (folder / "alignment.json").write_text("{}", encoding="utf-8")
        (folder / "alignment.npz").write_bytes(b"npz")
        sessions.modify(created, lambda current: current.data.update(last_output=str(dub_video)))

        bad = self.client.post(f"{API}/lip-sync", json={"session": created.id, "engine": "unknown"})
        self.assertEqual(bad.status_code, 400)
        self.assertIn("Unsupported lip-sync engine", bad.json()["error"])
        for invalid in (
            {"inference_steps": "abc"},
            {"guidance_scale": True},
            {"bbox_shift": "bad"},
            {"tbdub_mode": "turbo"},
        ):
            bad_opt = self.client.post(f"{API}/lip-sync", json={"session": created.id, **invalid})
            self.assertEqual(bad_opt.status_code, 400)

        forwarded: list[dict] = []

        def fake_render(**kwargs):
            forwarded.append({
                "engine": kwargs.get("engine"),
                "bbox_shift": kwargs.get("bbox_shift"),
                "inference_steps": kwargs.get("inference_steps"),
                "guidance_scale": kwargs.get("guidance_scale"),
                "tbdub_mode": kwargs.get("tbdub_mode"),
                "runtime": kwargs.get("runtime"),
            })
            out = dub_video.with_name("clip.lipsync.mp4")
            out.write_bytes(b"mp4-lipsync")
            yield out

        def run_job(_run, _owner, _session, _family, values, callback):
            return callback(*_json.loads(_json.dumps(values)))

        with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                patch("h3_ui.dubbing.page.run_job", run_job), \
                patch("h3_ui.dubbing.handlers.render_dub_lip_sync", fake_render):
            ok = self.client.post(f"{API}/lip-sync", json={
                "session": created.id,
                "engine": "latentsync",
                "bbox_shift": 99,
                "inference_steps": 120,
                "guidance_scale": 5.0,
            })
            self.assertEqual(ok.status_code, 200)
            self.assertIsNone(self.wait("lip-sync", created.id)["error"])

            ok_tbdub = self.client.post(f"{API}/lip-sync", json={
                "session": created.id,
                "engine": "tbdub",
                "tbdub_mode": "Teacher",
                "feather": 9,
            })
            self.assertEqual(ok_tbdub.status_code, 200)
            self.assertIsNone(self.wait("lip-sync", created.id)["error"])

        self.assertEqual(len(forwarded), 2)
        self.assertEqual(forwarded[0]["engine"], "latentsync")
        self.assertEqual(forwarded[0]["bbox_shift"], 15)
        self.assertEqual(forwarded[0]["inference_steps"], 50)
        self.assertEqual(forwarded[0]["guidance_scale"], 3.0)
        self.assertIs(forwarded[0]["runtime"], self.runtime)
        self.assertEqual(forwarded[1]["engine"], "tbdub")
        self.assertEqual(forwarded[1]["tbdub_mode"], "teacher")

    def test_lip_sync_endpoint_forwards_h3_settings_for_h3_engine_only(self):
        import json as _json
        from h3_app.refinement import H3_REFINEMENT_FIELDS
        from h3_app.dubbing.results import player_folder

        created = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hi", "translation": "Salut"}])
        out_dir = self.runtime.outputs_dir / "dubbing"
        out_dir.mkdir(parents=True)
        dub_video = out_dir / "clip.mp4"
        dub_video.write_bytes(b"mp4")
        folder = player_folder(dub_video)
        folder.mkdir(parents=True)
        (folder / "alignment.json").write_text("{}", encoding="utf-8")
        (folder / "alignment.npz").write_bytes(b"npz")
        sessions.modify(created, lambda current: current.data.update(last_output=str(dub_video)))

        sample_h3 = {
            "mode": "Reference media",
            "attention_mode": "Sage 2",
            "video_encoder": "Original",
            "use_sol_vae": False,
            "prompt": "ignored-extra-field",
        }
        seen_owners = []
        app = FastAPI()
        store = JOBS.store
        install_owner_cookie(app, store)

        def read_h3(owner):
            seen_owners.append(owner)
            return sample_h3

        install_dubbing_page(app, self.handlers, gpu=self.gpu, h3_values=read_h3)
        client = TestClient(app)

        forwarded = []

        def fake_render(**kwargs):
            forwarded.append((kwargs.get("engine"), kwargs.get("refinement")))
            out = dub_video.with_name("clip.lipsync.mp4")
            out.write_bytes(b"mp4-lipsync")
            yield out

        def run_job(_run, _owner, _session, _family, values, callback):
            return callback(*_json.loads(_json.dumps(values)))

        with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                patch("h3_ui.dubbing.page.run_job", run_job), \
                patch("h3_ui.dubbing.handlers.render_dub_lip_sync", fake_render):
            res_h3 = client.post(f"{API}/lip-sync", json={"session": created.id})
            self.assertEqual(res_h3.status_code, 200)
            for _ in range(100):
                run = client.get(f"{API}/run", params={"session": created.id}).json()["runs"]["lip-sync"]
                if run and not run["active"]:
                    break
                time.sleep(0.05)

            res_h3_explicit = client.post(f"{API}/lip-sync", json={"session": created.id, "engine": "h3"})
            self.assertEqual(res_h3_explicit.status_code, 200)
            for _ in range(100):
                run = client.get(f"{API}/run", params={"session": created.id}).json()["runs"]["lip-sync"]
                if run and not run["active"]:
                    break
                time.sleep(0.05)

            res_mt = client.post(f"{API}/lip-sync", json={"session": created.id, "engine": "musetalk"})
            self.assertEqual(res_mt.status_code, 200)
            for _ in range(100):
                run = client.get(f"{API}/run", params={"session": created.id}).json()["runs"]["lip-sync"]
                if run and not run["active"]:
                    break
                time.sleep(0.05)

        self.assertEqual(len(seen_owners), 1)
        expected = {name: sample_h3[name] for name in H3_REFINEMENT_FIELDS if name in sample_h3}
        self.assertEqual(forwarded[0], (None, None))
        self.assertEqual(forwarded[1], ("h3", expected))
        self.assertEqual(forwarded[2], ("musetalk", None))

    def test_lip_sync_clear_history_keeps_only_active_shot_take_and_dub_output(self):
        from h3_app.dubbing.lip_sync import load_lip_sync_takes, save_lip_sync_takes
        from h3_app.dubbing.results import player_folder

        created = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hi", "translation": "Salut"}])
        out_dir = self.runtime.outputs_dir / "dubbing"
        out_dir.mkdir(parents=True, exist_ok=True)
        dub_video = out_dir / "clip.mp4"
        dub_video.write_bytes(b"dub-mp4")
        folder = player_folder(dub_video)
        takes_dir = folder / "lip_sync_takes"
        cache_dir = folder / "lip_sync_cache"
        takes_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        (takes_dir / "take1.mp4").write_bytes(b"old-preview")
        (takes_dir / "take2.mp4").write_bytes(b"active-preview")
        (cache_dir / "win1.mp4").write_bytes(b"old-cache")
        (cache_dir / "win2.mp4").write_bytes(b"active-cache")
        save_lip_sync_takes(dub_video, {
            "version": 1,
            "dub": dub_video.name,
            "shots": {
                "0:speaker1": {
                    "active_take_id": "t2",
                    "takes": [
                        {"id": "t1", "number": 1, "preview_file": "take1.mp4",
                         "windows": [{"cache_file": "win1.mp4"}]},
                        {"id": "t2", "number": 2, "preview_file": "take2.mp4",
                         "windows": [{"cache_file": "win2.mp4"}]},
                    ],
                },
            },
        })
        sessions.modify(created, lambda current: current.data.update(last_output=str(dub_video)))

        res = self.client.post(f"{API}/lip-sync-clear-history", json={"session": created.id})
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual(data["outcome"]["removed_takes"], 1)
        self.assertEqual(data["outcome"]["kept_takes"], 1)
        self.assertIn("Cleared 1 history take", data["message"])
        self.assertTrue(dub_video.is_file())
        self.assertFalse((takes_dir / "take1.mp4").exists())
        self.assertTrue((takes_dir / "take2.mp4").is_file())
        self.assertFalse((cache_dir / "win1.mp4").exists())
        self.assertTrue((cache_dir / "win2.mp4").is_file())
        saved = load_lip_sync_takes(dub_video)
        self.assertEqual([t["id"] for t in saved["shots"]["0:speaker1"]["takes"]], ["t2"])

    def test_enhance_endpoint_and_line_editing_preserve_plain_translation(self):
        from h3_app.dubbing import enhance as dub_enhance

        created = self.session([
            {"start": 0, "end": 2, "speaker": "speaker1", "source": "Hello!", "translation": "Bonjour !"},
            {"start": 3, "end": 5, "speaker": "speaker2", "source": "Really?", "translation": "Vraiment ?"},
        ], target_language="French")

        # 1. Source prompt and plan expose Drama 3 audio tags option
        boot = self.client.get(f"{API}/boot").json()
        self.assertIn("drama3_tags", boot["project_keys"])
        self.assertIn("enhance_target", boot["project_keys"])
        self.assertEqual([t["key"] for t in boot["enhance_targets"]], ["drama3", "breeze_tts2", "both"])

        src_prompt = self.client.post(f"{API}/source-prompt", json={
            "target_language": "French", "translate": True, "drama3_tags": True,
        }).json()["prompt"]
        self.assertIn("drama3_text", src_prompt)

        steps = self.client.post(f"{API}/plan", json={
            "pipeline": pipeline.PIPELINE_GEMINI, "target_language": "French",
            "translate": True, "drama3_tags": True,
        }).json()["steps"]
        self.assertTrue(any("Drama 3 audio tags" in step["detail"] for step in steps))

        # 2. Enhance a specific selected line (line index 1) via /dubbing/api/enhance
        def fake_run_job(_run, _owner, _session, _family, values, callback):
            return callback(*json.loads(json.dumps(values)))

        with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                patch("h3_ui.dubbing.page.run_job", fake_run_job), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
                patch.object(dub_enhance, "_request_drama3_batch",
                             return_value={"1": "Vraiment [surprised, rising] <emphasis>?</emphasis>"}):
            res = self.client.post(f"{API}/enhance", json={
                "session": created.id, "picked": [1], "target": "drama3",
            })
            self.assertEqual(res.status_code, 200, res.text)
            done = self.wait("lines", created.id)
            self.assertIsNone(done["error"])

        board = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]
        self.assertEqual(board["readiness"]["drama3_enhanced"], 1)
        self.assertEqual(board["board"]["lines"][0]["drama3_text"], "")
        self.assertIn("[surprised, rising]", board["board"]["lines"][1]["drama3_text"])
        self.assertEqual(board["board"]["lines"][1]["translation"], "Vraiment ?")

        # 3. Translate line 1 from Drama 3 format -> Breeze-TTS-2
        with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                patch("h3_ui.dubbing.page.run_job", fake_run_job), \
                patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            res_breeze = self.client.post(f"{API}/enhance", json={
                "session": created.id, "picked": [1], "target": "breeze_tts2",
            })
            self.assertEqual(res_breeze.status_code, 200)
            self.assertIsNone(self.wait("lines", created.id)["error"])

        board2 = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]
        self.assertEqual(board2["readiness"]["breeze_enhanced"], 1)
        self.assertIn("surprised, rising", board2["board"]["lines"][1]["breeze_instructions"])

        # 4. Table edits to other lines keep enhanced fields; editing a line's plain translation clears stale tags
        rows = [
            [1, "0:00.0", "0:02.0", "speaker1", "Hello!", "Salut !", True],
            [2, "0:03.0", "0:05.0", "speaker2", "Really?", "Vraiment ?", True],
        ]
        after_table = self.client.put(f"{API}/lines", json={"session": created.id, "rows": rows}).json()["session"]
        self.assertIn("[surprised, rising]", after_table["board"]["lines"][1]["drama3_text"])
        self.assertTrue(after_table["board"]["lines"][1]["breeze_instructions"])

        key1 = {"index": 1, "start": 3, "speaker": "speaker2", "source": "Really?"}
        edited = self.client.patch(f"{API}/line", json={
            "session": created.id, "key": key1, "start": "0:03.0", "end": "0:05.0",
            "speaker": "speaker2", "original": "Really?", "translation": "Sérieusement ?", "dub": True,
        }).json()["session"]
        self.assertEqual(edited["board"]["lines"][1]["translation"], "Sérieusement ?")
        self.assertEqual(edited["board"]["lines"][1]["drama3_text"], "")
        self.assertEqual(edited["board"]["lines"][1]["breeze_instructions"], "")

    def test_line_split_restore_undo_and_table_timestamp_preserves_enhanced_tags(self):
        created = self.session([
            {
                "start": 0.0,
                "end": 4.0,
                "speaker": "speaker1",
                "source": "Hello there, how are you today?",
                "translation": "Bonjour, comment allez-vous aujourd'hui ?",
                "drama3_text": "Bonjour, [warm] comment allez-vous aujourd'hui ?",
                "breeze_text": "(smiles) Bonjour, comment allez-vous aujourd'hui ?",
                "breeze_instructions": "Warm greeting.",
            },
        ], target_language="French")

        # Updating timestamp & speaker in Table mode without changing translation preserves enhanced tags
        table_res = self.client.put(f"{API}/lines", json={
            "session": created.id,
            "rows": [[1, "0:00.2", "0:04.2", "host", "Hello there, how are you today?", "Bonjour, comment allez-vous aujourd'hui ?", True]],
        })
        self.assertEqual(table_res.status_code, 200, table_res.text)
        line0 = table_res.json()["session"]["board"]["lines"][0]
        self.assertEqual(line0["speakerId"], "host")
        self.assertAlmostEqual(line0["s"], 0.2, places=2)
        self.assertIn("[warm]", line0["drama3_text"])
        self.assertIn("(smiles)", line0["breeze_text"])
        self.assertEqual(line0["breeze_instructions"], "Warm greeting.")

        # Splitting the line creates two timed halves
        split_res = self.client.post(f"{API}/line/split", json={
            "session": created.id,
            "focus": 0,
        })
        self.assertEqual(split_res.status_code, 200, split_res.text)
        split_lines = split_res.json()["session"]["board"]["lines"]
        self.assertEqual(len(split_lines), 2)
        self.assertEqual(split_lines[0]["source"], "Hello there,")
        self.assertEqual(split_lines[1]["source"], "how are you today?")
        self.assertGreater(split_lines[0]["e"], 0.2)
        self.assertAlmostEqual(split_lines[1]["e"], 4.2, places=2)

        # Restoring snapshot (Undo) brings back the exact single-line state with tags intact
        restore_res = self.client.post(f"{API}/lines/restore", json={
            "session": created.id,
            "segments": [{
                "start": 0.2,
                "end": 4.2,
                "speaker": "host",
                "source": "Hello there, how are you today?",
                "translation": "Bonjour, comment allez-vous aujourd'hui ?",
                "drama3_text": "Bonjour, [warm] comment allez-vous aujourd'hui ?",
                "dub": True,
            }],
        })
        self.assertEqual(restore_res.status_code, 200, restore_res.text)
        restored = restore_res.json()["session"]["board"]["lines"]
        self.assertEqual(len(restored), 1)
        self.assertIn("[warm]", restored[0]["drama3_text"])

    def test_project_rename_delete_batch_summaries_and_preview_media_routes(self):
        from h3_app.audio import pcm as audio_pcm

        tone = (0.2 * np.sin(np.linspace(0, 2 * np.pi * 220 * 1.2, int(pipeline.RATE * 1.2)))).astype(np.float32)
        created = self.session([
            {"start": 0.0, "end": 1.2, "speaker": "speaker1", "source": "Hello", "translation": "Hola"},
        ], target_language="Spanish", pipeline=pipeline.PIPELINE_MOSS)
        audio_path = created.root / "audio.wav"
        audio_pcm.write_wav(tone, pipeline.RATE, audio_path)
        sessions.modify(created, lambda cur: cur.set_file("audio", audio_path))

        # Save project and inspect batch summaries
        save_res = self.client.post(f"{API}/project/save", json={
            "name": "Pilot Ep",
            "session": created.id,
            "source": str(self.media),
            "settings": {"target_language": "Spanish", "pipeline": pipeline.PIPELINE_MOSS},
        })
        self.assertEqual(save_res.status_code, 200, save_res.text)
        batch = self.client.get(f"{API}/batch").json()
        self.assertIn("Pilot Ep", batch["projects"])
        summary = next(s for s in batch["summaries"] if s["name"] == "Pilot Ep")
        self.assertEqual(summary["segments"], 1)
        self.assertEqual(summary["target_language"], "Spanish")

        # Preview source media & speaker sample endpoints
        src_media = self.client.get(f"{API}/source-media", params={"session": created.id})
        self.assertEqual(src_media.status_code, 200)
        self.assertEqual(src_media.content, b"media")
        spk_sample = self.client.get(f"{API}/speaker-sample", params={"session": created.id, "speaker": 0})
        self.assertEqual(spk_sample.status_code, 200)
        self.assertTrue(spk_sample.content.startswith(b"RIFF"))

        # Rename and delete project
        ren_res = self.client.post(f"{API}/project/rename", json={"old_name": "Pilot Ep", "name": "Pilot Final"})
        self.assertEqual(ren_res.status_code, 200, ren_res.text)
        self.assertIn("Pilot Final", ren_res.json()["projects"])
        self.assertNotIn("Pilot Ep", ren_res.json()["projects"])

        del_res = self.client.post(f"{API}/project/delete", json={"name": "Pilot Final"})
        self.assertEqual(del_res.status_code, 200, del_res.text)
        self.assertNotIn("Pilot Final", del_res.json()["projects"])

    def test_table_edits_and_clears_drama3_enhanced_text(self):
        created = self.session([
            {
                "start": 0.0,
                "end": 3.0,
                "speaker": "speaker1",
                "source": "Are you sure?",
                "translation": "Are you sure?",
                "drama3_text": "Are you [whispering] sure?",
                "breeze_text": "(whispers) Are you sure?",
                "breeze_instructions": "Softly",
            },
        ], target_language="English")

        # Editing Drama 3 enhanced via Table 8th column updates drama3_text and keeps Breeze fields.
        res = self.client.put(f"{API}/lines", json={
            "session": created.id,
            "rows": [[1, "0:00.0", "0:03.0", "speaker1", "Are you sure?", "Are you sure?", True, "Are you [urgent] sure?"]],
        })
        self.assertEqual(res.status_code, 200, res.text)
        line = res.json()["session"]["board"]["lines"][0]
        self.assertEqual(line["drama3_text"], "Are you [urgent] sure?")
        self.assertEqual(line["breeze_text"], "(whispers) Are you sure?")
        self.assertEqual(line["breeze_instructions"], "Softly")

        # Clearing the 8th column removes drama3_text.
        cleared = self.client.put(f"{API}/lines", json={
            "session": created.id,
            "rows": [[1, "0:00.0", "0:03.0", "speaker1", "Are you sure?", "Are you sure?", True, ""]],
        })
        self.assertEqual(cleared.status_code, 200, cleared.text)
        self.assertEqual(cleared.json()["session"]["board"]["lines"][0]["drama3_text"], "")

        # Editing drama3_text via inspector PATCH /line saves it without altering plain translation.
        key = {"index": 0, "start": 0.0, "speaker": "speaker1", "source": "Are you sure?"}
        patched = self.client.patch(f"{API}/line", json={
            "session": created.id, "key": key, "start": "0:00.0", "end": "0:03.0",
            "speaker": "speaker1", "original": "Are you sure?", "translation": "Are you sure?",
            "dub": True, "drama3_text": "Are you [soft, hesitant] sure?",
        })
        self.assertEqual(patched.status_code, 200, patched.text)
        patched_line = patched.json()["session"]["board"]["lines"][0]
        self.assertEqual(patched_line["translation"], "Are you sure?")
        self.assertEqual(patched_line["drama3_text"], "Are you [soft, hesitant] sure?")

        row = [1, "0:00.0", "0:03.0", "speaker1", "Are you sure?", "I am sure.", True,
               patched_line["drama3_text"]]
        changed = self.client.put(f"{API}/lines", json={"session": created.id, "rows": [row]})
        self.assertEqual(changed.json()["session"]["board"]["lines"][0]["drama3_text"], "")
        row[5], row[7] = "Yes.", "[urgent] Yes."
        changed = self.client.put(f"{API}/lines", json={"session": created.id, "rows": [row]})
        self.assertIn("Yes.", changed.json()["session"]["board"]["lines"][0]["drama3_text"])

    def test_player_script_skips_detached_roots_and_exposes_lifecycle_hooks(self):
        script = self.client.get("/dubbing/player.js").text
        self.assertIn("if (!root.isConnected) continue;", script)
        self.assertIn("if (clock.textContent !== nextClock) clock.textContent = nextClock;", script)
        self.assertIn("element.__h3SyncPlayers = setup;", script)
        self.assertIn("element.__h3TeardownPlayers =", script)

    def test_manual_lines_prompt_refine_and_drama3_enhancement_options(self):
        created = self.session([
            {"start": 0.0, "end": 2.0, "speaker": "speaker1", "source": "Hello there!", "translation": "Salut là !"},
            {"start": 2.5, "end": 4.5, "speaker": "speaker2", "source": "Are you sure?", "translation": "Es-tu sûr ?"},
        ], target_language="French")

        # 1. Manual refine mode includes both original and current translation
        refine_prompt = self.client.post(f"{API}/lines-prompt", json={
            "session": created.id, "picked": [0, 1], "target_language": "French",
            "mode": "refine", "drama3_tags": False,
        })
        self.assertEqual(refine_prompt.status_code, 200, refine_prompt.text)
        refine_data = refine_prompt.json()
        self.assertIn("Refine each existing", refine_data["prompt"])
        self.assertIn('"current": "Salut là !"', refine_data["prompt"])
        self.assertEqual(refine_data["request"]["mode"], "refine")

        applied_refine = self.client.post(f"{API}/lines-reply", json={
            "session": created.id,
            "request": refine_data["request"],
            "reply": '["Coucou !", "Tu es sûr ?"]',
        })
        self.assertEqual(applied_refine.status_code, 200, applied_refine.text)
        lines = applied_refine.json()["session"]["board"]["lines"]
        self.assertEqual([line["translation"] for line in lines], ["Coucou !", "Tu es sûr ?"])

        # 2. Manual refine + Drama 3 tags saves both plain translation and sanitized drama3_text
        refine_d3 = self.client.post(f"{API}/lines-prompt", json={
            "session": created.id, "picked": [0, 1], "target_language": "French",
            "mode": "refine", "drama3_tags": True,
        }).json()
        self.assertIn('"drama3_text"', refine_d3["prompt"])
        self.assertTrue(refine_d3["request"]["drama3_tags"])

        reply_d3 = json.dumps([
            {"translation": "Salut, mon ami!", "drama3_text": "Salut, [warm] mon ami!"},
            {"translation": "T'es sûr?", "drama3_text": "Different words entirely"},
        ], ensure_ascii=False)
        applied_d3 = self.client.post(f"{API}/lines-reply", json={
            "session": created.id, "request": refine_d3["request"], "reply": reply_d3,
        }).json()
        lines2 = applied_d3["session"]["board"]["lines"]
        self.assertEqual(lines2[0]["translation"], "Salut, mon ami!")
        self.assertEqual(lines2[0]["drama3_text"], "Salut, [warm] mon ami!")
        # Line 1 had mismatched spoken words in drama3_text -> plain translation saved, bad drama3_text rejected
        self.assertEqual(lines2[1]["translation"], "T'es sûr?")
        self.assertEqual(lines2[1]["drama3_text"], "")
        self.assertIn("kept plain", applied_d3["status"])

        # 3. Manual Drama 3 enhance-only mode keeps plain translation verbatim and populates drama3_text
        enhance_only = self.client.post(f"{API}/lines-prompt", json={
            "session": created.id, "picked": [1], "target_language": "French",
            "mode": "enhance", "drama3_tags": True,
        }).json()
        self.assertEqual(enhance_only["request"]["mode"], "enhance")
        self.assertIn("T'es sûr?", enhance_only["prompt"])
        applied_enh = self.client.post(f"{API}/lines-reply", json={
            "session": created.id,
            "request": enhance_only["request"],
            "reply": json.dumps([{"drama3_text": "T'es [soft, hesitant] sûr?"}], ensure_ascii=False),
        }).json()
        line1 = applied_enh["session"]["board"]["lines"][1]
        self.assertEqual(line1["translation"], "T'es sûr?")
        self.assertEqual(line1["drama3_text"], "T'es [soft, hesitant] sûr?")

    def test_refine_endpoint_and_enhance_with_optional_refine_translations(self):
        from h3_app.dubbing import enhance as dub_enhance, gemini as dub_gemini

        created = self.session([
            {
                "start": 0.0, "end": 2.0, "speaker": "speaker1",
                "source": "Hello there!", "translation": "Salut là !",
                "breeze_text": "(chuckles) Salut là !", "breeze_instructions": "Warm",
            },
            {
                "start": 2.5, "end": 4.5, "speaker": "speaker2",
                "source": "Are you sure?", "translation": "Es-tu sûr ?",
                "drama3_text": "Es-tu [hesitant] sûr ?",
            },
        ], target_language="French")

        boot = self.client.get(f"{API}/boot").json()
        self.assertIn("enhance_refine", boot["project_keys"])

        def fake_run_job(_run, _owner, _session, _family, values, callback):
            return callback(*json.loads(json.dumps(values)))

        # 1. Automated /dubbing/api/refine updates plain translation and clears stale tags
        with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                patch("h3_ui.dubbing.page.run_job", fake_run_job), \
                patch.object(dub_gemini, "refine", return_value=["Coucou !"]) as refine_mock:
            res = self.client.post(f"{API}/refine", json={
                "session": created.id, "picked": [0], "target_language": "French",
                "shorten_lines": True, "readings": False,
            })
            self.assertEqual(res.status_code, 200, res.text)
            done = self.wait("lines", created.id)
            self.assertIsNone(done["error"])
            self.assertTrue(refine_mock.called)
            self.assertTrue(refine_mock.call_args.kwargs["shorten"])

        board = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]
        self.assertEqual(board["board"]["lines"][0]["translation"], "Coucou !")
        self.assertEqual(board["board"]["lines"][0]["breeze_text"], "")

        # 2. Enhance lines (Drama 3) with refine_translations=True refines translation & tags together
        with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                patch("h3_ui.dubbing.page.run_job", fake_run_job), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
                patch.object(
                    dub_enhance, "_request_drama3_refine_batch",
                    return_value={"0": ("Salut toi!", "Salut [warm and cheerful] toi! [chuckles]")},
                ):
            res_d3 = self.client.post(f"{API}/enhance", json={
                "session": created.id, "picked": [0], "target": "drama3",
                "refine_translations": True, "style": "Natural", "notes": "Keep casual",
            })
            self.assertEqual(res_d3.status_code, 200, res_d3.text)
            done_d3 = self.wait("lines", created.id)
            self.assertIsNone(done_d3["error"])
            self.assertIn("Refined and enhanced", done_d3["status"])

        board2 = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]
        self.assertEqual(board2["board"]["lines"][0]["translation"], "Salut toi!")
        self.assertEqual(board2["board"]["lines"][0]["drama3_text"], "Salut [warm and cheerful] toi! [chuckles]")

        # 3. Enhance lines (Breeze-TTS-2) with refine_translations=True refines translation first & clears stale drama3_text
        with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                patch("h3_ui.dubbing.page.run_job", fake_run_job), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
                patch.object(dub_gemini, "refine", return_value=["Tu es vraiment sûr?"]), \
                patch.object(
                    dub_enhance.breeze_script, "adapt_drama3_lines_for_breeze",
                    return_value=[
                        dub_enhance.breeze_script.BreezeAdaptedLine(
                            id="1", speaker="speaker2", language="fr",
                            instructions="Doucement, hésitant", text="Tu es vraiment sûr?",
                            source_mode="llm",
                        )
                    ],
                ):
            res_bz = self.client.post(f"{API}/enhance", json={
                "session": created.id, "picked": [1], "target": "breeze_tts2",
                "refine_translations": True,
            })
            self.assertEqual(res_bz.status_code, 200, res_bz.text)
            done_bz = self.wait("lines", created.id)
            self.assertIsNone(done_bz["error"])
            self.assertIn("Refined and enhanced", done_bz["status"])

        board3 = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]
        self.assertEqual(board3["board"]["lines"][1]["translation"], "Tu es vraiment sûr?")
        self.assertEqual(board3["board"]["lines"][1]["breeze_instructions"], "Doucement, hésitant")
        self.assertEqual(board3["board"]["lines"][1]["drama3_text"], "")

        # 4. Enhance lines (Both) with refine_translations=True updates translation, drama3_text, and Breeze atomically
        with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                patch("h3_ui.dubbing.page.run_job", fake_run_job), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
                patch.object(
                    dub_enhance, "_request_drama3_refine_batch",
                    return_value={"0": ("Bon sang, salut!", "Bon sang, [excited] salut!")},
                ), \
                patch.object(
                    dub_enhance.breeze_script, "adapt_drama3_lines_for_breeze",
                    return_value=[
                        dub_enhance.breeze_script.BreezeAdaptedLine(
                            id="0", speaker="speaker1", language="fr",
                            instructions="Enthousiaste", text="Bon sang, salut!",
                            source_mode="llm",
                        )
                    ],
                ) as breeze_adapt:
            res_both = self.client.post(f"{API}/enhance", json={
                "session": created.id, "picked": [0], "target": "both",
                "refine_translations": True,
            })
            self.assertEqual(res_both.status_code, 200, res_both.text)
            done_both = self.wait("lines", created.id)
            self.assertIsNone(done_both["error"])
            self.assertIn("Bon sang, [excited] salut!", breeze_adapt.call_args.args[0][0]["text"])

        board4 = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]
        self.assertEqual(board4["board"]["lines"][0]["translation"], "Bon sang, salut!")
        self.assertEqual(board4["board"]["lines"][0]["drama3_text"], "Bon sang, [excited] salut!")
        self.assertEqual(board4["board"]["lines"][0]["breeze_instructions"], "Enthousiaste")


if __name__ == "__main__":
    unittest.main()
