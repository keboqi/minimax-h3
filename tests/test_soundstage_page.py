"""The Soundstage page's JSON API: projects, the mix and its takes, settings and speech runs."""

import inspect
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient

from h3_app.soundstage.results import SOUNDSTAGE_FAMILY, script_fingerprint
from h3_app.errors import H3Error
from h3_app.generation.results import GenerationUpdate
from h3_app.jobs import JOBS
from h3_app.provenance import read_snapshot, write_snapshot
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.soundstage.controls import SOUNDSTAGE_SOUND_SLOTS, SOUNDSTAGE_VOICE_SLOTS, UPLOAD_VOICE
from h3_ui.soundstage.handlers import SoundstageHandlers
from h3_ui.soundstage.page import generation_values, install_soundstage_page

API = "/soundstage/api"
TAKE_MIA, TAKE_LEO = "a" * 32, "b" * 32


class SoundstagePageTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        self.output_dir = self.root / "output"
        self.clips = self.output_dir / "h3" / ".soundstage" / "clips"
        self.clips.mkdir(parents=True)
        (self.clips / "mia.wav").write_bytes(b"RIFF")
        self.takes = self.root / "takes"
        self.takes.mkdir()
        for key in (TAKE_MIA, TAKE_LEO):
            (self.takes / f"{key}.wav").write_bytes(b"RIFF")
        self.calls = []
        self.interrupted = []
        self.result = None
        actions = SimpleNamespace(generate_soundstage=self.generate, remix_soundstage=self.remix,
                                  regenerate_soundstage_line=self.regenerate, sync_soundstage_script_sounds=None)
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_soundstage_page(
            app, actions, store=self.store, output_dir=self.output_dir, takes_dir=lambda: self.takes,
            music=SimpleNamespace(generate_music3=self.generate_music, enhance_music3_prompt=self.write_music),
            interrupt=lambda request, family, job_id: self.interrupted.append((family, job_id)) or "Stopping.")
        self.client = TestClient(app)
        self.client.get(f"{API}/boot")

    # Fake speech actions: each records its inputs and reports one mix.
    def _speak(self, kind, values):
        self.calls.append((kind, values))
        yield GenerationUpdate(None, "Speaking line 1…")
        result = str(self.result or self.mix())
        yield GenerationUpdate(result, "Done.")

    def generate(self, *values, publish, **options):
        self.speech_engine = options["tts_engine"]
        yield from self._speak("generate", values)

    def remix(self, *values, publish, **options):
        self.remix_options = options
        yield from self._speak("remix", values)

    def regenerate(self, line, *values, publish, **options):
        yield from self._speak("regenerate", (line, *values))

    def write_music(self, prompt, *values, **options):
        self.calls.append(("music brief", prompt, options))
        return "Soft piano and brushed drums", "Unexpected writer lyrics", "Written."

    def generate_music(self, *values):
        self.calls.append(("music", values))
        yield GenerationUpdate(str(self.music_clip), "Done.")

    def mix(self):
        path = self.output_dir / "drama3" / f"night_{uuid.uuid4().hex}.mp3"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ID3")
        write_snapshot(path, {"family": SOUNDSTAGE_FAMILY, "settings": {
            "title": "Night Market", "duration": 6.0, "word_timing": True,
            "script_fingerprint": script_fingerprint("Mia: Leo! You kept the stall open?\nLeo: Someone has to."),
            "chunks": [
                {"name": "Mia", "text": "Leo! [surprised] You kept the stall open?", "take": TAKE_MIA, "reused": True,
                 "ok": True, "warnings": [], "seconds": 2.1, "start": 0.0, "end": 2.1,
                 "lines": [{"text": "Leo! [surprised] You kept the stall open?", "start": 0.0, "end": 2.1,
                            "words": [{"text": "Leo", "start": 0.0, "end": 0.4},
                                      {"text": "You", "start": 0.6, "end": 0.8},
                                      {"text": "kept", "start": 0.8, "end": 1.1},
                                      {"text": "the", "start": 1.1, "end": 1.2},
                                      {"text": "stall", "start": 1.2, "end": 1.6},
                                      {"text": "open", "start": 1.6, "end": 2.1}]}]},
                {"name": "Leo", "text": "Someone has to.", "take": TAKE_LEO, "reused": False, "ok": True,
                 "warnings": ["Ends early"], "seconds": 1.5, "start": 2.5, "end": 4.0},
            ],
            "sounds": [{"name": "rain", "loop": True, "start": 0.0, "end": 6.0}],
        }})
        return path

    def save_project(self, name="Night Market", generated=True, **fields):
        data = {"text": "Mia: Leo! You kept the stall open?\nLeo: Someone has to.", "title": "Night Market",
                "script_mode": "Advanced", "tts_engine": "drama3", "temperature": 2.0, "top_p": 1.0, "top_k": 30,
                "shown_slots": 2, "voice_0_save_name": "Mia", "voice_0_audio": "mia.wav",
                "voice_0_transcript": "Hello there.", "voice_1_save_name": "Leo", **fields}
        self.store.save_soundstage_project(name, data)
        if generated:
            self.result = self.mix()
            self.store.mark_soundstage_generated(name, str(self.result))
        return data

    def ok(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def wait(self, name="Night Market"):
        for _ in range(200):
            run = self.ok(self.client.get(f"{API}/run", params={"name": name}))["run"]
            if not run["active"]:
                return run
            time.sleep(0.02)
        self.fail("The run did not finish.")

    def test_page_and_assets_are_served(self):
        page = self.client.get("/soundstage/")
        self.assertEqual(page.status_code, 200)
        self.assertIn('src="app.js"', page.text)
        self.assertEqual(self.client.get("/soundstage/app.css").status_code, 200)
        self.assertEqual(self.client.get("/soundstage/editing.js").status_code, 200)
        self.assertEqual(self.client.get("/soundstage/other.txt").status_code, 404)

    @unittest.skipUnless(which("ffmpeg"), "Background music mixing needs FFmpeg")
    def test_remix_applies_background_music_and_reuses_it_after_toggling(self):
        import numpy as np
        from h3_app.drama3.serving import audio

        data = self.save_project()
        rate = 48000
        audio.save_mp3(np.zeros((6 * rate, 2), dtype=np.float32), rate, self.result)
        self.music_clip = self.root / "music.wav"
        cue = (0.6 * np.sin(np.arange(rate) * (2 * np.pi * 440 / rate))).astype(np.float32)
        self.music_clip.write_bytes(audio.encode_wav(cue, rate))
        params = {"name": "Night Market"}
        original = self.ok(self.client.get(f"{API}/project", params=params))["result"]

        pending = self.ok(self.client.patch(f"{API}/project/music", params=params, json={"music_enabled": True}))
        self.assertTrue(pending["music_pending"])
        self.assertEqual(pending["result"], original)
        self.assertEqual(self.calls, [])
        self.ok(self.client.post(f"{API}/speak", params=params, json={"action": "remix"}))
        self.assertIsNone(self.wait()["error"])
        self.assertIn(data["text"], self.calls[0][1])
        self.assertEqual(self.calls[0][2]["vocals"], "Instrumental")
        self.assertEqual([call[0] for call in self.calls], ["music brief", "music", "remix"])
        from h3_app.audio.music import INSTRUMENTAL_LYRICS
        self.assertEqual(self.calls[1][1][2], INSTRUMENTAL_LYRICS)
        self.assertIn("Purely instrumental background music, no vocals.", self.calls[1][1][1])
        project = self.ok(self.client.get(f"{API}/project", params=params))
        self.assertTrue(project["background_music"])
        self.assertEqual(project["result"]["music"], {"start": 0, "end": 6.0})
        self.assertEqual(project["result"]["lines"], original["lines"])
        self.assertEqual(project["result"]["takes"], original["takes"])
        self.assertNotEqual(project["result"]["version"], original["version"])

        scored = self.client.get(f"{API}/audio", params=params)
        self.assertEqual(scored.status_code, 200)
        path = self.root / "download.mp3"
        path.write_bytes(scored.content)
        samples = audio.load_audio_file(path, rate)
        self.assertEqual(len(samples), 6 * rate)
        self.assertGreater(np.max(np.abs(samples[5 * rate:5 * rate + rate // 2])), 0.05)

        disabled = self.ok(self.client.patch(f"{API}/project/music", params=params, json={"music_enabled": False}))
        self.assertFalse(disabled["music_pending"])
        self.assertTrue(disabled["background_music"])
        self.assertEqual(disabled["result"], original)
        self.assertEqual(self.client.get(f"{API}/audio", params=params).content, self.result.read_bytes())
        reenabled = self.ok(self.client.patch(f"{API}/project/music", params=params, json={"music_enabled": True}))
        self.assertFalse(reenabled["music_pending"])
        self.assertEqual([call[0] for call in self.calls].count("music"), 1)
        self.assertEqual(self.client.get(f"{API}/audio", params=params).content, scored.content)

    @unittest.skipUnless(which("ffmpeg"), "Background music mixing needs FFmpeg")
    def test_background_music_can_be_added_before_speaking(self):
        import numpy as np
        from h3_app.drama3.serving import audio

        self.save_project(generated=False)
        self.result = self.mix()
        self.music_clip = self.root / "music.wav"
        recording = audio.encode_wav(np.zeros(48000, dtype=np.float32), 48000)
        self.result.write_bytes(recording)
        self.music_clip.write_bytes(recording)
        params = {"name": "Night Market"}
        draft = self.ok(self.client.get(f"{API}/project", params=params))
        self.assertFalse(draft["music_settings"]["music_enabled"])
        self.ok(self.client.patch(f"{API}/project/music", params=params, json={"music_enabled": True}))
        self.assertEqual(self.calls, [])
        self.ok(self.client.post(f"{API}/speak", params=params, json={"action": "generate"}))
        self.assertIsNone(self.wait()["error"])
        self.assertEqual([call[0] for call in self.calls], ["music brief", "music", "generate"])
        project = self.ok(self.client.get(f"{API}/project", params=params))
        self.assertTrue(project["background_music"])
        self.assertIn("music", project["result"])

    def test_background_music_caption_strips_verbose_vocal_details(self):
        from h3_app.audio.music import INSTRUMENTAL_LYRICS, clean_instrumental_caption
        from h3_ui.soundstage.page_music import music_caption

        raw = (
            "Global Metadata:\nAmbient felt piano, 74 BPM, D minor.\n"
            "Vocal Details:\nNo lead singer, no backing choir, no humming or ad-libs.\n"
            "Arrangement:\n[Intro] Soft felt piano.\n[Instrumental] Warm cello.\n[Outro] Fade."
        )
        cleaned = clean_instrumental_caption(raw)
        self.assertIn("Vocal Details:\nStrictly instrumental, no vocals.", cleaned)
        self.assertNotIn("choir", cleaned)
        self.assertNotIn("humming", cleaned)
        self.assertIn("Arrangement:\n[Intro] Soft felt piano.", cleaned)

        seen = []

        def fake_write(prompt, _model, _key, lyrics, *_rest, **_kwargs):
            seen.append((prompt, lyrics))
            return raw, "", "ok"

        out = music_caption(fake_write, {"text": "Mia: Rain tonight.", "title": "Storm"}, {})
        self.assertEqual(seen[0][1], INSTRUMENTAL_LYRICS)
        self.assertIn("Vocal Details:\nStrictly instrumental, no vocals.", out)

    def test_failed_music_encode_preserves_the_previous_mix(self):
        self.save_project(background_music="bed.wav", music_enabled=False)
        params = {"name": "Night Market"}
        previous = self.result
        self.result = self.mix()
        (self.clips / "bed.wav").write_bytes(b"RIFF")
        enabled = self.ok(self.client.patch(f"{API}/project/music", params=params, json={"music_enabled": True}))
        self.assertTrue(enabled["music_pending"])

        with patch("h3_ui.soundstage.page_music.mixed_audio", side_effect=H3Error("Music encoding failed.")):
            self.ok(self.client.post(f"{API}/speak", params=params, json={"action": "remix"}))
            self.assertEqual(self.wait()["error"], "Music encoding failed.")

        project = self.ok(self.client.get(f"{API}/project", params=params))
        self.assertTrue(project["music_pending"])
        self.assertNotIn("music", project["result"])
        self.assertEqual(project["result"]["file"], previous.name)
        self.assertEqual(self.client.get(f"{API}/audio", params=params).content, previous.read_bytes())

    @unittest.skipUnless(which("ffmpeg"), "Background music mixing needs FFmpeg")
    def test_music_volume_and_ducking_control_the_saved_audio(self):
        import numpy as np
        from h3_app.drama3.serving import audio

        self.save_project(background_music="bed.wav")
        rate = 48000
        time_axis = np.arange(6 * rate) / rate
        bed = 0.4 * np.sin(2 * np.pi * 440 * time_axis)
        foreground = 0.18 * np.sin(2 * np.pi * 997 * time_axis)
        base = np.zeros((len(time_axis), 2), dtype=np.float32)
        base[rate:2 * rate] = foreground[rate:2 * rate, None]  # centered dialogue
        base[3 * rate:4 * rate] = foreground[3 * rate:4 * rate, None] * [1, -1]  # wide effect
        audio.save_mp3(base, rate, self.result)
        (self.clips / "bed.wav").write_bytes(audio.encode_wav(bed, rate))
        params = {"name": "Night Market"}

        def patch_music(**body):
            self.ok(self.client.patch(f"{API}/project/music", params=params, json=body))
            self.ok(self.client.post(f"{API}/speak", params=params, json={"action": "remix"}))
            self.assertIsNone(self.wait()["error"])
            return self.ok(self.client.get(f"{API}/project", params=params))

        def download():
            response = self.client.get(f"{API}/audio", params=params)
            self.assertEqual(response.status_code, 200)
            path = self.root / "download.mp3"
            path.write_bytes(response.content)
            return audio.load_audio_file(path, rate, stereo=True)[:, 0]

        def level(samples, start):
            window = slice(round(start * rate), round((start + 0.1) * rate))
            carrier = np.exp(-2j * np.pi * 440 * time_axis[window])
            return float(2 * abs(np.mean(samples[window] * carrier)))

        quiet = patch_music(music_volume=20, music_ducking=False)
        quiet_audio = download()
        loud = patch_music(music_volume=40)
        loud_audio = download()
        self.assertAlmostEqual(level(loud_audio, 0.6) / level(quiet_audio, 0.6), 2, delta=0.06)
        self.assertNotEqual(quiet["result"]["version"], loud["result"]["version"])
        self.assertAlmostEqual(level(loud_audio, 1.6), level(loud_audio, 3.6), delta=0.01)

        ducked = patch_music(music_ducking=True)
        ducked_audio = download()
        self.assertNotEqual(loud["result"]["version"], ducked["result"]["version"])
        for start in (1.6, 3.6):
            self.assertAlmostEqual(level(ducked_audio, start) / level(loud_audio, start), 0.5, delta=0.06)
        self.assertGreater(level(ducked_audio, 3.0), level(ducked_audio, 3.6))
        self.assertGreater(level(ducked_audio, 5.5), level(ducked_audio, 4.5))
        self.assertEqual(self.ok(self.client.get(f"{API}/project", params=params))["music_settings"],
                         {"music_enabled": True, "music_volume": 40, "music_ducking": True})
        muted = patch_music(music_volume=0)
        self.assertTrue(muted["background_music"])
        self.assertEqual(self.client.get(f"{API}/audio", params=params).content, self.result.read_bytes())

    def test_generating_music_reenables_background_music_after_disabling(self):
        self.save_project(music_enabled=False)
        self.music_clip = self.root / "fresh.wav"
        self.music_clip.write_bytes(b"RIFF")
        params = {"name": "Night Market"}

        self.ok(self.client.post(f"{API}/project/music", params=params, json={}))
        self.assertIsNone(self.wait()["error"])
        project = self.ok(self.client.get(f"{API}/project", params=params))
        self.assertTrue(project["background_music"])
        self.assertTrue(project["music_settings"]["music_enabled"])
        self.assertTrue(project["music_pending"])

    @unittest.skipUnless(which("ffmpeg"), "Background music mixing needs FFmpeg")
    def test_regenerating_music_updates_timeline_mix_immediately(self):
        import numpy as np
        from h3_app.drama3.serving import audio

        rate = 48000
        self.save_project(background_music="old.wav", music_enabled=True,
                          applied_music={"background_music": "old.wav", "music_enabled": True,
                                         "music_volume": 18, "music_ducking": True})
        audio.save_mp3(np.zeros((2 * rate, 2), dtype=np.float32), rate, self.result)
        old_wave = (0.3 * np.sin(np.arange(rate) * (2 * np.pi * 220 / rate))).astype(np.float32)
        (self.clips / "old.wav").write_bytes(audio.encode_wav(old_wave, rate))
        self.music_clip = self.root / "new.wav"
        new_wave = (0.6 * np.sin(np.arange(rate) * (2 * np.pi * 880 / rate))).astype(np.float32)
        self.music_clip.write_bytes(audio.encode_wav(new_wave, rate))
        params = {"name": "Night Market"}
        before = self.ok(self.client.get(f"{API}/project", params=params))

        self.ok(self.client.post(f"{API}/project/music", params=params, json={}))
        self.assertIsNone(self.wait()["error"])
        after = self.ok(self.client.get(f"{API}/project", params=params))
        self.assertFalse(after["music_pending"])
        self.assertNotEqual(after["background_music_file"], before["background_music_file"])
        self.assertNotEqual(after["result"]["version"], before["result"]["version"])

    def test_missing_music_clip_falls_back_to_speech_audio(self):
        self.save_project(background_music="missing.wav", music_enabled=True,
                          applied_music={"background_music": "missing.wav", "music_enabled": True,
                                         "music_volume": 18, "music_ducking": True})
        params = {"name": "Night Market"}
        response = self.client.get(f"{API}/audio", params=params)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, self.result.read_bytes())

    def test_music_unavailable_messages_distinguish_cpu_and_missing_engine(self):
        self.save_project()
        actions = SimpleNamespace(generate_soundstage=self.generate, remix_soundstage=self.remix,
                                  regenerate_soundstage_line=self.regenerate)
        for gpu, expected in ((False, "Open Soundstage in Studio to generate background music."),
                              (True, "Music 3 is unavailable here.")):
            with self.subTest(gpu=gpu):
                app = FastAPI()
                install_owner_cookie(app, self.store)
                install_soundstage_page(app, actions, store=self.store, output_dir=self.output_dir,
                                        takes_dir=lambda: self.takes, gpu=gpu, music=None)
                client = TestClient(app)
                boot = self.ok(client.get(f"{API}/boot"))
                self.assertFalse(boot["background_music"])
                refused = client.post(f"{API}/project/music", params={"name": "Night Market"}, json={})
                self.assertEqual(refused.status_code, 400)
                self.assertEqual(refused.json()["error"], expected)

    def test_workshop_allows_cpu_remix_while_blocking_gpu_speak(self):
        self.save_project()
        actions = SimpleNamespace(generate_soundstage=self.generate, remix_soundstage=self.remix,
                                  regenerate_soundstage_line=self.regenerate)
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_soundstage_page(app, actions, store=self.store, output_dir=self.output_dir,
                                takes_dir=lambda: self.takes, gpu=False, music=None)
        client = TestClient(app)
        params = {"name": "Night Market"}

        blocked = client.post(f"{API}/speak", params=params, json={"action": "generate"})
        self.assertEqual(blocked.status_code, 400)
        self.assertIn("GPU", blocked.json()["error"])

        remixed = client.post(f"{API}/speak", params=params, json={"action": "remix"})
        self.assertEqual(remixed.status_code, 200)

    def test_run_revision_waits_until_publish_mix_finishes(self):
        self.save_project(generated=False)
        params = {"name": "Night Market"}
        observed = []

        def publish_spy(store, name, result, soundtrack, clips, *, stopped):
            run = self.ok(self.client.get(f"{API}/run", params=params))["run"]
            observed.append(("before", run["revision"]))
            from h3_ui.soundstage.page_music import publish_mix
            publish_mix(store, name, result, soundtrack, clips, stopped=stopped)

        with patch("h3_ui.soundstage.page.publish_mix", side_effect=publish_spy):
            self.ok(self.client.post(f"{API}/speak", params=params, json={"action": "generate"}))
            done = self.wait()
        self.assertIsNone(done["error"])
        self.assertEqual(observed, [("before", 0)])
        self.assertGreater(done["revision"], 0)

    def test_generation_values_follow_the_speak_steps_input_order(self):
        data = self.save_project(generated=False)
        values = generation_values("Night Market", data, self.clips)
        names = [name for name in inspect.signature(SoundstageHandlers.generate_soundstage).parameters
                 if name not in ("self", "progress")]
        self.assertEqual(len(values), len(names))
        by_name = dict(zip(names, values))
        self.assertEqual(by_name["text"], data["text"])
        self.assertEqual(by_name["speaker_0_voice"], UPLOAD_VOICE)
        self.assertEqual(by_name["speaker_0_audio"], str(self.clips / "mia.wav"))
        self.assertEqual(by_name["speaker_0_transcript"], "Hello there.")
        self.assertIsNone(by_name["speaker_1_audio"])  # Leo has no clip yet.
        self.assertEqual(by_name["speaker_1_name"], "Leo")
        self.assertEqual(by_name["script_mode"], "Advanced")
        self.assertEqual(by_name["max_frames"], 8192)  # Saved before the field existed: the step's default.
        self.assertEqual(by_name["project_name"], "Night Market")
        self.assertEqual(len([name for name in names if name.startswith("sound_")]), 5 * SOUNDSTAGE_SOUND_SLOTS)
        self.assertEqual(len([name for name in names if name.endswith("_name") and name.startswith("speaker_")]),
                         SOUNDSTAGE_VOICE_SLOTS)

    def test_a_project_shows_its_cast_lines_takes_and_sounds(self):
        self.save_project()
        self.save_project("Draft only", generated=False)
        boot = self.ok(self.client.get(f"{API}/boot"))
        self.assertEqual({row["name"]: row["generated"] for row in boot["projects"]},
                         {"Night Market": True, "Draft only": False})
        self.assertEqual(boot["presets"]["Expressive"], [2.0, 1.0, 30])
        project = self.ok(self.client.get(f"{API}/project", params={"name": "Night Market"}))
        self.assertEqual([(speaker["name"], speaker["ready"]) for speaker in project["cast"]],
                         [("Mia", True), ("Leo", False)])
        self.assertEqual(project["settings"]["preset"], "Expressive")
        result = project["result"]
        self.assertEqual(result["duration"], 6.0)
        # Cues are left out of what is heard, and aligned words keep their timing.
        self.assertEqual(result["lines"][0]["text"], "Leo! You kept the stall open?")
        self.assertEqual([word["text"] for word in result["lines"][0]["words"]["items"]][:2], ["Leo! ", "You "])
        self.assertIsNone(result["lines"][1]["words"])
        self.assertEqual([(take["speaker"], take["status"]) for take in result["takes"]],
                         [("Mia", "reused"), ("Leo", "flagged")])
        self.assertEqual(result["sounds"], [{"name": "rain", "loop": True, "start": 0.0, "end": 6.0}])
        self.assertIsNone(self.ok(self.client.get(f"{API}/project", params={"name": "Draft only"}))["result"])
        self.assertIn("error", self.client.get(f"{API}/project", params={"name": "Missing"}).json())

    def test_readiness_marks_changed_script_without_removing_the_mix(self):
        self.save_project()
        params = {"name": "Night Market"}
        before = self.ok(self.client.get(f"{API}/project", params=params))["result"]
        self.assertFalse(before["script_outdated"])
        self.ok(self.client.patch(f"{API}/project/script", params=params, json={"text": "Mia: A new line."}))
        after = self.ok(self.client.get(f"{API}/project", params=params))["result"]
        self.assertTrue(after["script_outdated"])
        self.assertEqual(before["version"], after["version"])

    def test_the_script_timeline_uses_the_mixs_real_timings_while_the_script_matches(self):
        data = self.save_project()
        preview = self.ok(self.client.post(f"{API}/preview", params={"name": "Night Market"},
                                           json={"text": data["text"], "script_mode": "Basic"}))
        self.assertTrue(preview["actual"])
        self.assertEqual(preview["duration"], 6.0)
        self.assertEqual([(line["text"], line["line"], line["start"], line["end"]) for line in preview["lines"]],
                         [("Leo! You kept the stall open?", 1, 0.0, 2.1), ("Someone has to.", 2, 2.5, 4.0)])
        # Basic mode stages no sounds, so the mix's bed has no script line to point at.
        self.assertEqual([(sound["name"], sound["line"]) for sound in preview["sounds"]], [("rain", None)])
        # An edited line, a script mode the mix wasn't spoken in, or no project: back to the estimate.
        for params, body in (({"name": "Night Market"}, {"text": data["text"] + "\nMia: One more.", "script_mode": "Basic"}),
                             ({"name": "Night Market"}, {"text": data["text"], "script_mode": "Advanced"}),
                             ({}, {"text": data["text"], "script_mode": "Basic"})):
            preview = self.ok(self.client.post(f"{API}/preview", params=params, json=body))
            self.assertNotIn("actual", preview)

    def test_script_timeline_rejects_changed_staging_and_unverifiable_legacy_mixes(self):
        from h3_ui.soundstage.page_script import preview_payload, spoken_payload
        from h3_ui.soundstage.result_view import script_preview_settings

        source = 'Mia: First.\n<#1#>\nLeo: Second.\n<sound name="bell" duration="2">Bell rings</sound>'
        settings = {**script_preview_settings(source, "Advanced"), "script_mode": "Advanced",
                    "script_fingerprint": script_fingerprint(source)}
        self.assertTrue(spoken_payload(preview_payload(source, "Advanced"), settings, "Advanced", source)["actual"])
        changes = [source.replace("<#1#>", "<#10#>"),
                   source.replace("Mia: First.", "Leo: Second.").replace("Leo: Second.\n<sound", "Mia: First.\n<sound"),
                   source.replace('duration="2"', 'duration="20"'),
                   source.split('\n<sound')[0],
                   source + '\n<sound name="door">A door opens</sound>',
                   source.replace("Mia: First.", "Mia: [whispering] First."),
                   source.replace("<#1#>\n", "<parallel>\n") + '\n</parallel>']
        for changed in changes:
            with self.subTest(script=changed):
                self.assertIsNone(spoken_payload(preview_payload(changed, "Advanced"), settings, "Advanced", changed))
        settings.pop("script_fingerprint")
        self.assertIsNone(spoken_payload(preview_payload(source, "Advanced"), settings, "Advanced", source))

    def test_only_the_projects_mix_and_its_own_takes_are_served(self):
        self.save_project()
        self.assertEqual(self.client.get(f"{API}/audio", params={"name": "Night Market"}).content, b"ID3")
        self.assertEqual(self.client.get(f"{API}/audio", params={"name": "Missing"}).status_code, 404)
        take = self.client.get(f"{API}/take", params={"name": "Night Market", "key": TAKE_MIA})
        self.assertEqual(take.status_code, 200)
        (self.takes / f"{'c' * 32}.wav").write_bytes(b"RIFF")
        for key in ("c" * 32, "../state", ""):
            self.assertEqual(self.client.get(f"{API}/take", params={"name": "Night Market", "key": key}).status_code,
                             404, key)

    def test_media_cache_tracks_the_published_mix_and_supports_seeking(self):
        self.save_project()
        params = {"name": "Night Market"}
        version = self.ok(self.client.get(f"{API}/project", params=params))["result"]["version"]
        params["v"] = version
        for route, extra in (("audio", {}), ("take", {"key": TAKE_MIA})):
            response = self.client.get(f"{API}/{route}", params={**params, **extra}, headers={"Range": "bytes=0-1"})
            self.assertEqual(response.status_code, 206)
            self.assertEqual(len(response.content), 2)
            self.assertEqual(response.headers["cache-control"], "private, max-age=31536000, immutable")
        export_params = {**params, "export": "1"}
        self.assertEqual(self.client.get(f"{API}/audio", params=export_params).status_code, 200)
        self.result.write_bytes(b"ID3new")
        self.assertEqual(self.client.get(f"{API}/audio", params=export_params).status_code, 409)
        self.assertIn("no-cache", self.client.get(f"{API}/audio", params=params).headers["cache-control"])
        self.assertNotEqual(self.ok(self.client.get(f"{API}/project", params=params))["result"]["version"], version)

    def test_settings_are_saved_with_the_project(self):
        self.save_project()
        project = self.ok(self.client.get(f"{API}/project", params={"name": "Night Market"}))
        self.assertTrue(project["settings"]["word_timing"])
        project = self.ok(self.client.patch(f"{API}/project/settings", params={"name": "Night Market"},
                                            json={"temperature": 0.7, "top_p": 0.7, "top_k": 30, "word_timing": False}))
        self.assertEqual(project["settings"]["preset"], "Strict")
        self.assertFalse(project["settings"]["word_timing"])
        data, _ = self.store.soundstage_project("Night Market")
        self.assertEqual((data["temperature"], data["word_timing"]), (0.7, False))
        self.assertEqual(data["voice_0_save_name"], "Mia")  # Everything else is kept.

    def test_new_project_uses_qwen_for_voice_design_and_drama3_for_speech(self):
        self.save_project(generated=False, tts_engine=None, temperature=None, top_p=None, top_k=None)
        project = self.ok(self.client.get(f"{API}/project", params={"name": "Night Market"}))
        self.assertEqual(project["cast_settings"]["voice_engine"], "Qwen3-TTS VoiceDesign")
        self.assertEqual(project["settings"]["tts_engine"], "drama3")
        self.assertEqual(project["settings"]["preset"], "Expressive")
        self.ok(self.client.post(f"{API}/speak", params={"name": "Night Market"}, json={"action": "generate"}))
        self.assertIsNone(self.wait()["error"])
        self.assertEqual(self.speech_engine, "drama3")

    def test_speaking_runs_the_saved_project_as_a_job(self):
        self.save_project()
        run = self.ok(self.client.post(f"{API}/speak", params={"name": "Night Market"},
                                       json={"action": "generate"}))["run"]
        self.assertTrue(run["active"])
        run = self.wait()
        self.assertIsNone(run["error"])
        self.assertEqual(run["status"], "Done.")
        self.assertEqual(self.speech_engine, "drama3")
        kind, values = self.calls[-1]
        self.assertEqual((kind, values[0], values[-1]), ("generate", self.store.soundstage_project("Night Market")[0]["text"],
                                                         "Night Market"))

    def test_speech_take_preview_and_remix_are_scoped_to_the_line(self):
        from h3_app.soundstage.results import result_settings

        self.save_project()
        params = {"name": "Night Market"}
        key = "ss" + "e" * 32
        (self.takes / f"{key}.wav").write_bytes(b"RIFFalternate")
        settings = result_settings(self.result)
        settings["chunks"][0]["auditions"] = [
            {"id": key, "number": 2, "batch": "one", "auto": False, "score": 81, "ok": True}]
        write_snapshot(self.result, {"family": SOUNDSTAGE_FAMILY, "settings": settings})
        self.ok(self.client.patch(f"{API}/project/settings", params=params, json={"speech_takes": 9}))
        project = self.ok(self.client.get(f"{API}/project", params=params))
        self.assertEqual(project["settings"]["speech_takes"], 3)
        self.assertEqual(project["result"]["takes"][0]["auditions"][0]["score"], 81)
        self.assertEqual(self.client.get(f"{API}/take", params={**params, "key": key}).content, b"RIFFalternate")
        body = {"action": "remix", "line": TAKE_LEO, "speech_pick": key}
        self.assertIn("error", self.client.post(f"{API}/speak", params=params, json=body).json())
        body["line"] = TAKE_MIA
        self.ok(self.client.post(f"{API}/speak", params=params, json=body))
        self.assertIsNone(self.wait()["error"])
        self.assertEqual(self.remix_options["speech_pick"], (TAKE_MIA, key))
        self.assertEqual(self.remix_options["speech_takes"], 3)

    def test_regenerate_needs_a_take_of_this_mix_and_remix_needs_a_mix(self):
        self.save_project()
        refused = self.client.post(f"{API}/speak", params={"name": "Night Market"},
                                   json={"action": "regenerate", "line": "f" * 32})
        self.assertIn("Choose a line", refused.json()["error"])
        self.ok(self.client.post(f"{API}/speak", params={"name": "Night Market"},
                                 json={"action": "regenerate", "line": TAKE_LEO}))
        self.wait()
        self.assertEqual(self.calls[-1][0], "regenerate")
        self.assertEqual(self.calls[-1][1][0], TAKE_LEO)
        self.save_project("Draft only", generated=False)
        refused = self.client.post(f"{API}/speak", params={"name": "Draft only"}, json={"action": "remix"})
        self.assertIn("Speak the project once", refused.json()["error"])
        self.assertIn("Unknown", self.client.post(f"{API}/speak", params={"name": "Night Market"},
                                                  json={"action": "delete"}).json()["error"])

    def test_a_failed_run_reports_why(self):
        self.save_project()

        def failing(*values, publish, **options):
            yield GenerationUpdate(None, "Error: Speaker 1 has no voice.\n\nTimings")

        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_soundstage_page(
            app, SimpleNamespace(generate_soundstage=failing, remix_soundstage=self.remix, regenerate_soundstage_line=self.regenerate),
            store=self.store, output_dir=self.output_dir, takes_dir=lambda: self.takes)
        self.client = TestClient(app)
        self.client.get(f"{API}/boot")
        self.ok(self.client.post(f"{API}/speak", params={"name": "Night Market"}, json={"action": "generate"}))
        run = self.wait()
        self.assertEqual(run["error"], "Speaker 1 has no voice.")
        self.assertEqual(run["status"], "Error: Speaker 1 has no voice.")

    def test_interrupt_stops_only_this_projects_run(self):
        self.save_project()
        self.assertEqual(self.ok(self.client.post(f"{API}/interrupt", params={"name": "Night Market"}))["message"],
                         "This project isn't speaking.")

    def test_clear_history_takes_removes_unused_takes_and_keeps_active_mix_and_media(self):
        self.save_project()
        snapshot = read_snapshot(self.result)
        chunks = snapshot["settings"]["chunks"]
        chunks.append(dict(chunks[0]))
        write_snapshot(self.result, snapshot)
        project = self.ok(self.client.get(f"{API}/project", params={"name": "Night Market"}))
        self.assertEqual([line["take"] for line in project["result"]["lines"]], [0, 1, 2])
        stale_key = "c" * 32
        (self.takes / f"{stale_key}.wav").write_bytes(b"RIFF-stale")

        published = self.output_dir / "h3" / "night_market_illustrated_00001.mp4"
        published.parent.mkdir(parents=True, exist_ok=True)
        published.write_bytes(b"mp4-media")

        cleared = self.ok(self.client.post(f"{API}/project/clear-history-takes", params={"name": "Night Market"}))
        self.assertEqual(cleared["outcome"]["removed_takes"], 1)
        self.assertEqual(cleared["outcome"]["kept_takes"], 2)
        self.assertFalse((self.takes / f"{stale_key}.wav").exists())
        self.assertTrue((self.takes / f"{TAKE_MIA}.wav").is_file())
        self.assertTrue((self.takes / f"{TAKE_LEO}.wav").is_file())
        self.assertTrue(Path(self.result).is_file())
        self.assertTrue(published.is_file())


if __name__ == "__main__":
    unittest.main()
