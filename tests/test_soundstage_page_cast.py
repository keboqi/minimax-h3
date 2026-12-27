"""The Soundstage page's Cast & sounds step: speakers, sounds, clips, the libraries and cast jobs.

The tab's own handlers run against a temporary workspace; only the GPU work is replaced.
"""

import dataclasses
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from fastapi import FastAPI
from fastapi.testclient import TestClient
import gradio as gr

from h3_app.jobs import JOBS
from h3_app.prompt_writers.soundstage import DRAMA3_SCRIPT_ADVANCED
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.soundstage.bindings import SoundstageActions
from h3_ui.soundstage.controls import SOUNDSTAGE_SOUND_SLOTS, SOUNDSTAGE_VOICE_SLOTS, UPLOAD_VOICE
from h3_ui.soundstage.handlers import SoundstageHandlers, SoundstageServices
from h3_ui.soundstage.page import install_soundstage_page

API = "/soundstage/api"
NAME = {"name": "Night Market"}


def write_wav(path: Path, seconds=0.5):
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * int(16000 * seconds))
    return path


class CastFixture(unittest.TestCase):
    """A project on a page whose GPU work is faked, and helpers to drive it."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        self.runtime = SimpleNamespace(outputs_dir=self.root / "outputs", output_dir=self.root / "outputs" / "h3",
                                       input_dir=self.root / "input", prompt_systems={})
        workspace = patch.dict("os.environ", {"H3_WORKSPACE_DIR": str(self.root / "workspace")})
        workspace.start()
        self.addCleanup(workspace.stop)
        self.made = self.root / "made"
        self.made.mkdir()
        self.calls = []
        self.handlers = SoundstageHandlers(SoundstageServices(runtime_config=lambda: self.runtime, stage_file=lambda *args: "",
                                                      generation_services=lambda: None, free_gpu=lambda: None))
        actions = dataclasses.replace(SoundstageActions.of(self.handlers, interrupt=lambda *args, **kwargs: ""),
                                      generate_soundstage_voice=self.fake_voice, generate_soundstage_sound=self.fake_sound,
                                      transcribe_soundstage_voice=self.fake_transcribe, generate_soundstage=self.fake_speak,
                                      repair_soundstage_words=self.fake_words,
                                      generate_soundstage_voice_takes=self.fake_takes)
        self.actions = actions
        # Everything missing goes through the tab's prepare handler, which calls these.
        self.handlers.generate_soundstage_voices = self.fake_voices
        self.handlers.generate_soundstage_sounds = self.fake_sounds
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_soundstage_page(app, actions, store=self.store, output_dir=self.root / "outputs",
                                takes_dir=lambda: self.root / "takes", runtime_config=lambda: self.runtime)
        self.client = TestClient(app)
        self.client.get(f"{API}/boot")
        self.ok(self.client.post(f"{API}/projects", json=NAME))

    # Fake GPU work, in the shapes the tab's handlers answer with.
    def fake_voice(self, description, preview, language, *settings):
        self.calls.append(("voice", description, preview, language, settings[0]))
        yield gr.skip(), gr.skip(), "Preparing Qwen VoiceDesign."
        transcript = next(self.transcripts) if hasattr(self, "transcripts") else preview
        yield str(write_wav(self.made / "voice.wav")), gr.update(value=transcript, interactive=True), "Voice generated."

    def fake_sound(self, description, duration):
        self.calls.append(("sound", description, duration))
        yield str(write_wav(self.made / "sound.wav")), "Sound generated with Stable Audio 3 Medium; ready to save."

    def fake_transcribe(self, audio, model):
        self.calls.append(("transcribe", Path(audio).parent.name, model))
        return "Fresh plums, two for one.", "Transcribed with Qwen3-ASR."

    def fake_voices(self, *values):
        self.calls.append(("voices", values))
        updates = [gr.skip()] * (3 * SOUNDSTAGE_VOICE_SLOTS)
        updates[0:3] = [str(write_wav(self.made / "mia.wav")), gr.update(value="Hello there."), "Voice generated."]
        yield (*updates, "Generated 1 of 1 speaker voices.")

    def fake_sounds(self, *values):
        updates = [gr.skip()] * (2 * SOUNDSTAGE_SOUND_SLOTS)
        updates[0:2] = [str(write_wav(self.made / "rain.wav")), "Sound generated."]
        yield (*updates, "Generated 1 of 1 sound clips.")

    def fake_speak(self, *values, publish, **options):
        """Report a rendered mix so the page can publish it."""
        from h3_app.soundstage.results import SOUNDSTAGE_FAMILY
        from h3_app.generation.results import GenerationUpdate
        from h3_app.provenance import write_snapshot

        self.calls.append(("speak", values))
        mix = write_wav(self.made / f"mix_{len(self.calls)}.wav")
        write_snapshot(mix, {"family": SOUNDSTAGE_FAMILY, "settings": {"duration": 0.5, "chunks": [], "sounds": []}})
        yield GenerationUpdate(None, "Speaking…")
        yield GenerationUpdate(str(mix), "Done.")

    def fake_words(self, output):
        self.calls.append(("words", output))
        if getattr(self, "words_fail", False):
            yield gr.skip(), "Word alignment unavailable: the aligner is not installed"
            return
        yield gr.skip(), "Aligning 1 take…"
        yield "<div></div>", "Aligned 1 of 1 takes."

    def fake_takes(self, key, count, description, transcript, *settings):
        self.calls.append(("takes", key, count, settings[0]))
        clips = [None] * 4
        yield (*[gr.update(value=None) for _ in clips], gr.skip(), None, "Generating…")
        for index in range(count):
            clips[index] = str(write_wav(self.made / f"try_{index}.wav", seconds=0.2 + index / 10))
        brief = {"key": key, "description": description, "transcript": transcript}
        yield (*[gr.update(value=clip, visible=index < count) for index, clip in enumerate(clips)], gr.skip(), brief,
               f"Generated {count} of {count} new voices.")

    def voiced_mia(self, group="Global"):
        """Mia with an uploaded clip and transcript, saved to ``group``; returns her saved key."""
        self.patch_slot("voice", 0, save_name="Mia", description="A bright vendor.", transcript="Fresh plums.")
        with write_wav(self.root / "mine.wav").open("rb") as handle:
            self.ok(self.client.post(f"{API}/project/slot/upload", params={**NAME, "kind": "voice", "slot": 0},
                                     files={"file": ("mine.wav", handle, "audio/wav")}))
        self.patch_slot("voice", 0, transcript="Fresh plums.")
        if group != "Global":
            self.ok(self.client.post(f"{API}/library/groups", json={"name": group}))
            self.ok(self.client.patch(f"{API}/project/cast-settings", params=NAME, json={"speaker_group": group}))
        self.ok(self.client.post(f"{API}/project/slot/save", params={**NAME, "kind": "voice", "slot": 0}, json={}))
        return self.store.soundstage_project("Night Market")[0]["voice_0_preset"]

    def wait_speech(self):
        for _ in range(300):
            run = self.ok(self.client.get(f"{API}/run", params=NAME))["run"]
            if run and not run["active"]:
                return run
            time.sleep(0.02)
        self.fail("The run did not finish.")

    def ok(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertNotIn("error", data)
        return data

    def wait(self):
        for _ in range(300):
            run = self.ok(self.client.get(f"{API}/project", params=NAME))["cast_run"]
            if run and not run["active"]:
                return run
            time.sleep(0.02)
        self.fail("The cast run did not finish.")

    def patch_slot(self, kind, slot, **body):
        return self.ok(self.client.patch(f"{API}/project/slot", params={**NAME, "kind": kind, "slot": slot}, json=body))


class SoundstagePageCastTests(CastFixture):
    def test_grouped_cast_scoring_keeps_each_brief_transcript_and_duration(self):
        from h3_app.llm import decisions
        from h3_ui.soundstage.page_adapter import CastProgress, SlotProgress
        from h3_ui.soundstage.page_audition import audition

        clips = [str(write_wav(self.made / f"take{i}.wav", i)) for i in (1, 2)]
        run = SimpleNamespace(stop_requested=False, slots={})
        data = {"sound_0_duration": 1, "sound_1_duration": 2,
                "voice_0_preview_text": "Hello", "voice_1_preview_text": "Goodbye"}

        def generate(number):
            frame = CastProgress(tuple(SlotProgress(kind, i, clips[number - 1], f"{i}/{number}")
                                       for kind in ("voice", "sound") for i in range(2)))
            yield frame
            yield frame

        def score(questions, blocks, **kwargs):
            return {key: {"type": "score", "score": 4 if key in ("s0_match_1", "s1_match_2") else 1,
                          "legend": dict.fromkeys(range(5))}
                    for key in questions if "_match_" in key}

        with (patch.object(decisions, "key_or_none", return_value="key"),
              patch.object(decisions, "decide", side_effect=score) as decide):
            frames = list(audition(generate, {"voice": 2, "sound": 2}, data, run, batch=True))
        self.assertEqual(decide.call_count, 2)
        winners = [slot for frame in frames for slot in frame.slots]
        self.assertEqual(len(winners), 4)
        for item in winners:
            self.assertEqual([row["auto"] for row in item.takes], [item.slot == 0, item.slot == 1])
            if item.kind == "voice":
                self.assertEqual(item.transcript, f"{item.slot}/{item.slot + 1}")
            else:
                metrics = item.takes[item.slot]["breakdown"]["metrics"]
                self.assertEqual(next(m["score"] for m in metrics if m["label"] == "Duration fit"), 100)

    def test_legacy_sound_slots_expand_and_preserve_overrides_on_open(self):
        script = "\n".join(f'<sound name="fx{i}">Effect {i}</sound>' for i in range(53))
        with self.store.edit_soundstage_project("Night Market") as data:
            data.update(text=script, shown_sound_slots=16, script_mode=DRAMA3_SCRIPT_ADVANCED,
                        sound_0_description="Custom", sound_0_audio="keep.wav", sound_0_duration=7)
            for i in range(16):
                data[f"sound_{i}_save_name"] = f"fx{i}"
        project = self.ok(self.client.get(f"{API}/project", params=NAME))
        self.assertEqual(len(project["sounds"]), 53)
        self.assertEqual(project["sounds"][0]["description"], "Custom")
        self.patch_slot("sound", 52, description="Footsteps on marble")
        added = self.ok(self.client.post(f"{API}/project/slots", params={**NAME, "kind": "sound"}, json={"add": True}))
        self.assertEqual(added["sounds"][-1]["slot"], 53)
        saved, _ = self.store.soundstage_project("Night Market")
        self.assertEqual(saved["sound_0_audio"], "keep.wav")
        self.assertEqual(saved["sound_52_description"], "Footsteps on marble")
        self.assertEqual(saved["text"], script)

    def test_sound_regeneration_selected_and_all(self):
        script = '\n'.join(f'<sound name="fx{i}">Effect {i}</sound>' for i in range(3))
        self.ok(self.client.patch(f"{API}/project/script", params=NAME, json={
            "text": script, "script_mode": DRAMA3_SCRIPT_ADVANCED}))
        self.ok(self.client.patch(f"{API}/project/cast-settings", params=NAME,
                                  json={"sound_takes": 2, "skip_existing_sounds": False}))
        for slots in ([], [99]):
            self.assertIn("error", self.client.post(f"{API}/project/make", params=NAME,
                                                    json={"target": "sounds", "slots": slots}).json())
        first = write_wav(self.made / "first.wav")
        second = write_wav(self.made / "second.wav", 0.8)
        with (patch("h3_app.stable_audio.generate_sound_references",
                    side_effect=[[first] * 3, [second] * 3, [first], [first]]) as make,
              patch("h3_app.audio.decision_qc.evaluate_cast_slots",
                    side_effect=lambda slots, **kw: [(paths[1], {"winner": {"score": 92}})
                                                     for paths, _ in slots]) as grouped,
              patch("h3_app.audio.decision_qc.pick_best_sfx_take",
                    side_effect=lambda paths, **kw: (paths[1], {"winner": {"score": 92}})) as pick):
            self.ok(self.client.post(f"{API}/project/make", params=NAME,
                                     json={"target": "sounds", "regenerate_all": True}))
            self.assertIsNone(self.wait()["error"])
            before, _ = self.store.soundstage_project("Night Market")
            grouped.assert_called_once()
            self.assertEqual(len(grouped.call_args.args[0]), 3)
            pick.assert_not_called()
            self.ok(self.client.post(f"{API}/project/make", params=NAME,
                                     json={"target": "sounds", "slots": [1]}))
            run = self.wait()
            self.assertIsNone(run["error"])
            self.assertIn("92/100", run["slots"]["sound:1"])
            self.assertEqual([len(call.args[0]) for call in make.call_args_list], [3, 3, 1, 1])
            self.assertEqual(pick.call_args.kwargs["prompt"], "Effect 1")
            after, _ = self.store.soundstage_project("Night Market")
            self.assertNotEqual(before["sound_1_audio"], after["sound_1_audio"])
            for slot in (0, 2):
                self.assertEqual(before[f"sound_{slot}_audio"], after[f"sound_{slot}_audio"])

        sounds = self.ok(self.client.get(f"{API}/project", params=NAME))["sounds"]
        self.assertEqual([len(item["takes"]) for item in sounds], [2, 4, 2])
        params = {**NAME, "kind": "sound", "slot": 1}
        older = sounds[1]["takes"][3]
        preview = self.client.get(f"{API}/project/take/audio", params={**params, "id": older["id"]})
        self.assertEqual(preview.content, second.read_bytes())
        picked = self.ok(self.client.post(f"{API}/project/slot/take", params=params, json={"id": older["id"]}))
        self.assertTrue(picked["sounds"][1]["takes"][3]["active"])
        self.assertEqual(self.store.soundstage_project("Night Market")[0]["sound_1_audio"], before["sound_1_audio"])
        self.assertIn("error", self.client.post(f"{API}/project/slot/take", params=params,
                                                json={"id": sounds[0]["takes"][0]["id"]}).json())

    def test_voice_audition_keeps_winning_transcript(self):
        self.patch_slot("voice", 0, description="Bright", preview_text="Hello")
        self.assertIn("error", self.client.patch(f"{API}/project/cast-settings", params=NAME,
                                                 json={"voice_takes": 4}).json())
        self.ok(self.client.patch(f"{API}/project/cast-settings", params=NAME, json={"voice_takes": 3}))
        self.transcripts = iter(["one", "two", "three"])
        with (patch("h3_app.audio.decision_qc.pick_best_voice_candidate",
                    side_effect=lambda paths, **kw: (paths[1], {"winner": {"score": 85}, "all": [
                        {"candidate_index": 2, "score": 85}, {"candidate_index": 3, "score": 70},
                        {"candidate_index": 1, "score": 42}]})) as pick):
            self.ok(self.client.post(f"{API}/project/make", params=NAME, json={"target": "voice", "slot": 0}))
            run = self.wait()
            self.assertIsNone(run["error"])
            self.assertEqual(len(pick.call_args.args[0]), 3)
            self.assertEqual(pick.call_args.kwargs["preview_text"], "Hello")
            self.assertIn("take 2 of 3", run["slots"]["voice:0"])
            saved, _ = self.store.soundstage_project("Night Market")
            self.assertEqual(saved["voice_0_transcript"], "two")

        takes = self.ok(self.client.get(f"{API}/project", params=NAME))["speakers"][0]["takes"]
        self.assertEqual([row["score"] for row in takes], [42, 85, 70])
        self.assertTrue(takes[1]["auto"] and takes[1]["active"])
        params = {**NAME, "kind": "voice", "slot": 0}
        self.patch_slot("voice", 0, transcript="Corrected two")
        for index, transcript in ((2, "three"), (1, "Corrected two")):
            self.ok(self.client.post(f"{API}/project/slot/take", params=params, json={"id": takes[index]["id"]}))
            speaker = self.ok(self.client.get(f"{API}/project", params=NAME))["speakers"][0]
            self.assertEqual(speaker["transcript"], transcript)
            self.assertEqual([row["active"] for row in speaker["takes"]], [i == index for i in range(3)])
            self.assertTrue(speaker["takes"][1]["auto"])

    def test_prepare_independent_counts_and_missing_decision_key(self):
        self.ok(self.client.patch(f"{API}/project/script", params=NAME, json={
            "text": 'Mia: Hello!\n<sound name="rain">Soft rain</sound>',
            "script_mode": DRAMA3_SCRIPT_ADVANCED}))
        self.patch_slot("voice", 0, description="Bright", preview_text="Hello!")
        self.ok(self.client.patch(f"{API}/project/cast-settings", params=NAME,
                                  json={"voice_takes": 2, "sound_takes": 3}))
        # Updating sound_takes does not overwrite music_takes, and music_takes can be set independently.
        cast_cfg = self.ok(self.client.get(f"{API}/project", params=NAME))["cast_settings"]
        self.assertEqual(cast_cfg["sound_takes"], 3)
        self.assertEqual(cast_cfg["music_takes"], 1)
        self.assertIn("error", self.client.patch(f"{API}/project/cast-settings", params=NAME,
                                                 json={"music_takes": 4}).json())
        self.ok(self.client.patch(f"{API}/project/cast-settings", params=NAME, json={"music_takes": 2}))
        self.assertEqual(self.ok(self.client.get(f"{API}/project", params=NAME))["cast_settings"]["music_takes"], 2)
        self.handlers.generate_soundstage_sounds = SoundstageHandlers.generate_soundstage_sounds.__get__(self.handlers)
        clip = write_wav(self.made / "rain.wav")
        with (patch("h3_app.stable_audio.generate_sound_references", return_value=[clip]) as make,
              patch("h3_app.llm.decisions.key_or_none", return_value=None),
              patch("h3_app.llm.decisions.decide") as decide):
            self.ok(self.client.post(f"{API}/project/make", params=NAME, json={"target": "prepare"}))
            run = self.wait()
            self.assertIsNone(run["error"])
            self.assertEqual(make.call_count, 3)
            self.assertEqual([bool(args[6]) for key, args in self.calls if key == "voices"], [True, True, False])
            decide.assert_not_called()
            for key in ("voice:0", "sound:0"):
                self.assertIn("first usable take", run["slots"][key])

    def test_dynamic_sound_batch_and_speech_inputs(self):
        from h3_app.soundstage.results import clips_dir
        from h3_ui.soundstage.page_adapter import generation_values

        script = "\n".join(f'<sound name="fx{i}">Effect {i}</sound>' for i in range(19))
        project = self.ok(self.client.patch(f"{API}/project/script", params=NAME, json={
            "text": script + '\n<sound name="fx18">Effect 18</sound>', "script_mode": DRAMA3_SCRIPT_ADVANCED}))
        self.assertEqual(len(project["sounds"]), 19)
        self.handlers.generate_soundstage_sounds = SoundstageHandlers.generate_soundstage_sounds.__get__(self.handlers)
        clip = write_wav(self.made / "mock.wav")
        with patch("h3_app.stable_audio.generate_sound_references", return_value=[clip] * 19) as make:
            self.ok(self.client.post(f"{API}/project/make", params=NAME, json={"target": "prepare"}))
            run = self.wait()
            self.assertIsNone(run["error"])
            self.assertEqual(len(make.call_args.args[0]), 19)
        saved, _ = self.store.soundstage_project("Night Market")
        self.assertTrue(saved["sound_18_audio"])
        saved.update(title="After Midnight", word_timing=False)
        values = generation_values("Night Market", saved, clips_dir(self.root / "outputs"))
        with patch("h3_app.generation.drama3.validate_drama3", side_effect=ValueError("stop before speech")) as validate:
            with self.assertRaisesRegex(ValueError, "stop before speech"):
                list(self.handlers.generate_soundstage(*values))
        request = validate.call_args.args[0]
        self.assertEqual(request.sounds[-1][0], "fx18")
        self.assertTrue(request.sounds[-1][1])
        self.assertEqual(request.title, "After Midnight")
        self.assertFalse(request.word_timing)

    def test_slot_revisions_track_visibility_and_nested_fields_independently(self):
        from h3_ui.soundstage.page_store import editing

        with editing(self.store, "Night Market") as data:
            data["shown_slots"] = 2
            data["voice_1_custom"] = {"notes": []}
        versions = dict(data["_slot_versions"])
        with editing(self.store, "Night Market") as data:
            data["voice_1_custom"]["notes"].append("quiet")
            data["title"] = "Updated"
        versions["voice:1"] += 1
        self.assertEqual(data["_slot_versions"], versions)
        for shown in (1, 2):
            with editing(self.store, "Night Market") as data:
                data["shown_slots"] = shown
            versions["voice:1"] += 1
            self.assertEqual(data["_slot_versions"], versions)

    def test_a_deleted_sound_file_is_not_reported_ready(self):
        from h3_app.soundstage import sounds
        saved = sounds.save_sound("rain", write_wav(self.root / "rain.wav"), "Steady rain", 5, self.runtime)
        with self.store.edit_soundstage_project("Night Market") as data:
            data["sound_0_preset"] = saved.name
        self.assertTrue(self.ok(self.client.get(f"{API}/project", params=NAME))["sounds"][0]["ready"])
        sounds.delete_sound(saved.name, self.runtime)
        entry = self.ok(self.client.get(f"{API}/project", params=NAME))["sounds"][0]
        self.assertFalse(entry["ready"])
        self.assertTrue(entry["missing"])

    def test_generation_does_not_replace_an_edited_slot(self):
        self.patch_slot("voice", 0, description="Original voice", preview_text="Hello there.")
        self.patch_slot("voice", 1, description="Other voice", preview_text="Good morning.")
        # Prepare calls this generator; edit slot zero before delivering its result.
        def voices(*values):
            self.patch_slot("voice", 0, description="New direction")
            yield from self.fake_voices(*values)
        self.handlers.generate_soundstage_voices = voices
        self.ok(self.client.post(f"{API}/project/make", params=NAME, json={"target": "prepare"}))
        run = self.wait()
        self.assertIn("slot changed", run["error"])
        data, _ = self.store.soundstage_project("Night Market")
        self.assertEqual(data["voice_0_description"], "New direction")
        self.assertFalse(data.get("voice_0_audio"))
        self.assertIn("voice:0", data["_cast_proposals"])
        params = {**NAME, "kind": "voice", "slot": 0}
        reviewed = self.ok(self.client.get(f"{API}/project/slot/proposal", params=params))
        self.assertEqual(self.client.get(f"{API}/project/slot/proposal/audio", params={**params, "id": reviewed["id"]}).status_code, 200)
        # A newer result arriving while the review dialog is open invalidates both
        # its audio URL and its Apply action without consuming the replacement.
        data["_cast_proposals"]["voice:0"]["id"] = "replacement"
        data["_cast_proposals"]["voice:0"]["patch"]["voice_0_transcript"] = "Replacement transcript."
        self.store.save_soundstage_project("Night Market", data)
        self.assertEqual(self.client.get(f"{API}/project/slot/proposal/audio", params={**params, "id": reviewed["id"]}).status_code, 404)
        for body in ({}, {"id": reviewed["id"]}):
            self.assertEqual(self.client.post(f"{API}/project/slot/proposal", params=params, json=body).status_code, 400)
        current = self.ok(self.client.get(f"{API}/project/slot/proposal", params=params))
        self.ok(self.client.post(f"{API}/project/slot/proposal", params=params, json={"id": current["id"]}))
        data, _ = self.store.soundstage_project("Night Market")
        self.assertTrue(data["voice_0_audio"])
        self.assertEqual(data["voice_0_description"], "New direction")
        self.assertEqual(data["voice_0_transcript"], "Replacement transcript.")

    def test_boot_offers_the_generators(self):
        boot = self.ok(self.client.get(f"{API}/boot"))
        self.assertIn("Qwen3-TTS VoiceDesign", boot["voice_engines"])
        self.assertIn("Auto", boot["languages"])
        self.assertEqual(boot["slots"], {"voices": SOUNDSTAGE_VOICE_SLOTS, "sounds": None})

    def test_speakers_are_edited_added_and_removed(self):
        project = self.patch_slot("voice", 0, save_name="Mia", description="A bright vendor.", preview_text="Plums!")
        mia = project["speakers"][0]
        self.assertEqual((mia["name"], mia["description"], mia["preview_text"], mia["ready"]), ("Mia", "A bright vendor.", "Plums!", False))
        self.assertEqual([speaker["name"] for speaker in project["cast"]], ["Mia"])
        project = self.ok(self.client.post(f"{API}/project/slots", params={**NAME, "kind": "voice"}, json={"add": True}))
        self.assertEqual([speaker["name"] for speaker in project["speakers"]], ["Mia", "Speaker 1"])
        self.assertEqual([speaker["name"] for speaker in project["cast"]], ["Mia"])  # An empty slot is no one yet.
        project = self.ok(self.client.post(f"{API}/project/slots", params={**NAME, "kind": "voice"}, json={"add": False}))
        self.assertEqual(len(project["speakers"]), 1)
        refused = self.client.patch(f"{API}/project/slot", params={**NAME, "kind": "voice", "slot": 99}, json={})
        self.assertIn("No such slot", refused.json()["error"])

    def test_an_uploaded_clip_is_kept_served_and_removed(self):
        self.patch_slot("voice", 0, save_name="Mia", transcript="old words")
        clip = write_wav(self.root / "mine.wav")
        with clip.open("rb") as handle:
            project = self.ok(self.client.post(f"{API}/project/slot/upload", params={**NAME, "kind": "voice", "slot": 0},
                                               files={"file": ("mine.wav", handle, "audio/wav")}))
        mia = project["speakers"][0]
        self.assertTrue(mia["ready"])
        self.assertEqual(mia["source"], "clip")
        self.assertEqual(mia["transcript"], "")  # A new clip needs its own transcript.
        self.assertEqual(self.client.get(mia["clip"]).content, clip.read_bytes())
        with (self.root / "notes.txt").open("wb") as handle:
            handle.write(b"text")
        with (self.root / "notes.txt").open("rb") as handle:
            refused = self.client.post(f"{API}/project/slot/upload", params={**NAME, "kind": "voice", "slot": 0},
                                       files={"file": ("notes.txt", handle, "text/plain")})
        self.assertIn("isn't an audio file", refused.json()["error"])
        project = self.ok(self.client.delete(f"{API}/project/slot/clip", params={**NAME, "kind": "voice", "slot": 0}))
        self.assertFalse(project["speakers"][0]["ready"])
        self.assertEqual(self.client.get(mia["clip"]).status_code, 404)

    def test_a_voice_saved_to_a_group_is_reused_in_another_slot(self):
        self.patch_slot("voice", 0, save_name="Mia", description="A bright vendor.")
        with write_wav(self.root / "mine.wav").open("rb") as handle:
            self.ok(self.client.post(f"{API}/project/slot/upload", params={**NAME, "kind": "voice", "slot": 0},
                                     files={"file": ("mine.wav", handle, "audio/wav")}))
        refused = self.client.post(f"{API}/project/slot/save", params={**NAME, "kind": "voice", "slot": 0}, json={})
        self.assertIn("transcript", refused.json()["error"])
        self.patch_slot("voice", 0, transcript="Fresh plums.")
        group = self.ok(self.client.post(f"{API}/library/groups", json={"name": "Lantern Lane"}))["group"]
        self.ok(self.client.patch(f"{API}/project/cast-settings", params=NAME, json={"speaker_group": group}))
        saved = self.ok(self.client.post(f"{API}/project/slot/save", params={**NAME, "kind": "voice", "slot": 0}, json={}))
        self.assertIn("Lantern Lane", saved["message"])
        self.assertEqual(saved["speakers"][0]["source"], "saved")
        library = self.ok(self.client.get(f"{API}/library", params={"group": group}))
        self.assertIn(group, library["groups"])
        self.assertEqual([speaker["name"] for speaker in library["speakers"]], ["Mia"])
        self.ok(self.client.post(f"{API}/project/slots", params={**NAME, "kind": "voice"}, json={"add": True}))
        project = self.ok(self.client.post(f"{API}/project/slot/use-saved", params={**NAME, "kind": "voice", "slot": 1},
                                           json={"key": library["speakers"][0]["key"]}))
        reused = project["speakers"][1]
        self.assertEqual((reused["name"], reused["source"], reused["ready"], reused["transcript"]),
                         ("Mia", "saved", True, "Fresh plums."))
        self.assertEqual(self.client.get(reused["clip"]).status_code, 200)
        project = self.patch_slot("voice", 1, source="upload")
        self.assertEqual(project["speakers"][1]["source"], "describe")

    def test_a_sound_is_described_saved_and_reused(self):
        self.ok(self.client.patch(f"{API}/project/script", params=NAME, json={
            "text": 'Mia: Plums!\n<sound name="rain" duration="8" loop="true">Steady rain on awnings</sound>',
            "script_mode": DRAMA3_SCRIPT_ADVANCED}))
        project = self.ok(self.client.get(f"{API}/project", params=NAME))
        rain = project["sounds"][0]
        self.assertEqual((rain["name"], rain["loop"], rain["ready"]), ("rain", True, False))
        with write_wav(self.root / "rain.wav").open("rb") as handle:
            self.ok(self.client.post(f"{API}/project/slot/upload", params={**NAME, "kind": "sound", "slot": 0},
                                     files={"file": ("rain.wav", handle, "audio/wav")}))
        saved = self.ok(self.client.post(f"{API}/project/slot/save", params={**NAME, "kind": "sound", "slot": 0}, json={}))
        self.assertEqual(saved["sounds"][0]["source"], "saved")
        library = self.ok(self.client.get(f"{API}/library"))
        self.assertEqual([sound["name"] for sound in library["sounds"]], ["rain"])
        project = self.ok(self.client.post(f"{API}/project/slots", params={**NAME, "kind": "sound"}, json={"add": True}))
        # The new, empty slot is listed (as open) so the page can select it.
        self.assertEqual([(sound["slot"], sound["open"], sound["ready"]) for sound in project["sounds"]],
                         [(0, False, True), (1, True, False)])
        project = self.patch_slot("sound", 1, save_name="thunder", description="Distant thunder", duration=4)
        self.assertEqual([(sound["name"], sound["duration"], sound["loop"]) for sound in project["sounds"]],
                         [("rain", 8, True), ("thunder", 4, None)])

    def test_adding_a_sound_opens_the_first_empty_slot(self):
        project = self.ok(self.client.post(f"{API}/project/slots", params={**NAME, "kind": "sound"}, json={"add": True}))
        self.assertEqual([(sound["slot"], sound["open"]) for sound in project["sounds"]], [(0, True)])
        # Adding again while it is still empty keeps the same slot instead of hiding more.
        again = self.ok(self.client.post(f"{API}/project/slots", params={**NAME, "kind": "sound"}, json={"add": True}))
        self.assertEqual([sound["slot"] for sound in again["sounds"]], [0])
        self.patch_slot("sound", 0, save_name="rain", description="Rain", duration=5)
        third = self.ok(self.client.post(f"{API}/project/slots", params={**NAME, "kind": "sound"}, json={"add": True}))
        self.assertEqual([(sound["slot"], sound["open"]) for sound in third["sounds"]], [(0, False), (1, True)])

    def test_making_one_voice_keeps_its_clip_and_transcript_in_the_slot(self):
        refused = self.client.post(f"{API}/project/make", params=NAME, json={"target": "voice", "slot": 0})
        self.assertIn("voice description", refused.json()["error"])
        self.patch_slot("voice", 0, save_name="Mia", description="A bright vendor.", preview_text="Fresh plums!")
        self.ok(self.client.post(f"{API}/project/make", params=NAME, json={"target": "voice", "slot": 0}))
        run = self.wait()
        self.assertIsNone(run["error"])
        self.assertEqual(run["slots"]["voice:0"], "Voice generated.")
        self.assertEqual(self.calls[-1], ("voice", "A bright vendor.", "Fresh plums!", "Auto", "Qwen3-TTS VoiceDesign"))
        mia = self.ok(self.client.get(f"{API}/project", params=NAME))["speakers"][0]
        self.assertEqual((mia["ready"], mia["source"], mia["transcript"]), (True, "clip", "Fresh plums!"))
        saved, _ = self.store.soundstage_project("Night Market")
        self.assertEqual(saved["voice_0_preset"], UPLOAD_VOICE)
        self.assertTrue((self.root / "outputs" / "h3" / ".soundstage" / "clips" / saved["voice_0_audio"]).is_file())

    def test_transcribing_fills_the_clips_transcript(self):
        with write_wav(self.root / "mine.wav").open("rb") as handle:
            self.ok(self.client.post(f"{API}/project/slot/upload", params={**NAME, "kind": "voice", "slot": 0},
                                     files={"file": ("mine.wav", handle, "audio/wav")}))
        self.ok(self.client.post(f"{API}/project/make", params=NAME, json={"target": "transcribe", "slot": 0}))
        self.wait()
        self.assertEqual(self.calls[-1][0], "transcribe")
        self.assertEqual(self.ok(self.client.get(f"{API}/project", params=NAME))["speakers"][0]["transcript"],
                         "Fresh plums, two for one.")

    def test_making_one_sound_and_everything_missing(self):
        self.ok(self.client.patch(f"{API}/project/script", params=NAME, json={
            "text": 'Mia: Plums!\n<sound name="rain" duration="8" loop="true">Steady rain on awnings</sound>',
            "script_mode": DRAMA3_SCRIPT_ADVANCED}))
        self.ok(self.client.post(f"{API}/project/make", params=NAME, json={"target": "sound", "slot": 0}))
        self.wait()
        self.assertEqual(self.calls[-1], ("sound", "Steady rain on awnings", 8))
        self.assertTrue(self.ok(self.client.get(f"{API}/project", params=NAME))["sounds"][0]["ready"])
        self.ok(self.client.delete(f"{API}/project/slot/clip", params={**NAME, "kind": "sound", "slot": 0}))
        self.patch_slot("voice", 0, save_name="Mia", description="A bright vendor.", preview_text="Hello there.")
        self.ok(self.client.post(f"{API}/project/make", params=NAME, json={"target": "prepare"}))
        run = self.wait()
        self.assertIsNone(run["error"])
        self.assertIn("Preparation finished", run["message"])
        project = self.ok(self.client.get(f"{API}/project", params=NAME))
        self.assertEqual((project["speakers"][0]["ready"], project["speakers"][0]["transcript"]), (True, "Hello there."))
        self.assertTrue(project["sounds"][0]["ready"])
        voices = self.calls[-1][1]
        self.assertEqual(voices[0], "Qwen3-TTS VoiceDesign")  # The project's voice generator.

    def test_one_cast_run_at_a_time_and_no_gpu_no_run(self):
        self.assertIn("Unknown", self.client.post(f"{API}/project/make", params=NAME, json={"target": "all"}).json()["error"])
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_soundstage_page(app, SoundstageActions.of(self.handlers, interrupt=lambda *args, **kwargs: ""),
                                store=self.store, output_dir=self.root / "outputs", takes_dir=lambda: self.root,
                                runtime_config=lambda: self.runtime, gpu=False)
        client = TestClient(app)
        client.get(f"{API}/boot")
        self.assertIn("Studio", client.post(f"{API}/project/make", params=NAME, json={"target": "prepare"}).json()["error"])

    def test_local_studio_allows_voice_design_and_sfx_without_comfy(self):
        env = {"H3_LOCAL_STUDIO": "1", "H3_LOCAL_GPU": "1"}
        with patch.dict("os.environ", env, clear=False), \
             patch("h3_gpu.detect_local_gpu", return_value=("NVIDIA GeForce RTX 3080 Ti", 12288)):
            app = FastAPI()
            install_owner_cookie(app, self.store)
            install_soundstage_page(
                app, self.actions,
                store=self.store, output_dir=self.root / "outputs", takes_dir=lambda: self.root,
                runtime_config=lambda: self.runtime, gpu=True,
            )
            client = TestClient(app)
            boot = self.ok(client.get(f"{API}/boot"))
            self.assertFalse(boot["gpu"])
            self.assertTrue(boot["voice_design_gpu"])
            self.assertTrue(boot["stable_audio_gpu"])
            self.assertTrue(boot["align_gpu"])
            stable_audio = next(m for m in boot["music_models"] if m["id"] == "stable_audio")
            self.assertTrue(stable_audio["available"])

            self.ok(client.patch(f"{API}/project/script", params=NAME, json={
                "text": 'Mia: Plums!\n<sound name="rain" duration="8" loop="true">Steady rain on awnings</sound>',
                "script_mode": DRAMA3_SCRIPT_ADVANCED,
            }))
            self.ok(client.patch(f"{API}/project/slot", params={**NAME, "kind": "voice", "slot": 0},
                                 json={"save_name": "Mia", "description": "A bright vendor.", "preview_text": "Fresh plums!"}))

            def wait_cast():
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    run = self.ok(client.get(f"{API}/project", params=NAME))["cast_run"]
                    if run and not run["active"]:
                        return run
                    time.sleep(0.02)
                self.fail("local studio cast run did not finish")

            self.ok(client.post(f"{API}/project/make", params=NAME, json={"target": "voice", "slot": 0}))
            self.assertIsNone(wait_cast()["error"])
            self.ok(client.post(f"{API}/project/make", params=NAME, json={"target": "sound", "slot": 0}))
            self.assertIsNone(wait_cast()["error"])

            # Clear clips and verify batch prepare works too.
            self.ok(client.delete(f"{API}/project/slot/clip", params={**NAME, "kind": "voice", "slot": 0}))
            self.ok(client.delete(f"{API}/project/slot/clip", params={**NAME, "kind": "sound", "slot": 0}))
            self.ok(client.post(f"{API}/project/make", params=NAME, json={"target": "prepare"}))
            self.assertIsNone(wait_cast()["error"])

            # ComfyUI-only transcribe stays blocked in Local Studio without ComfyUI.
            refused = client.post(f"{API}/project/make", params=NAME, json={"target": "transcribe", "slot": 0})
            self.assertEqual(refused.status_code, 400)
            self.assertIn("Studio", refused.json()["error"])

            # Library voice takes also work in Local Studio.
            saved = self.ok(client.post(f"{API}/project/slot/save", params={**NAME, "kind": "voice", "slot": 0}, json={}))
            key = saved["speakers"][0]["preset"]
            takes_resp = self.ok(client.post(f"{API}/library/speaker/takes", json={
                "key": key, "count": 1, "description": "Warm narrator.", "transcript": "Fresh plums!",
                "project": "Night Market",
            }))
            self.assertTrue(takes_resp["takes_run"]["id"])


class SoundstagePageAutoTests(CastFixture):
    """Auto and the speech settings, on the same fake GPU work."""

    WRITER = ("<|speaker:0|>Fresh plums, two for one.", "Rewrote the script.",
              [{"speaker_id": 0, "name": "Mia", "description": "A bright vendor.",
                "preview_text": "Fresh plums, two for one, only while the rain holds off tonight."}], "Night Market")

    def test_auto_rewrites_makes_the_cast_and_speaks(self):
        self.ok(self.client.patch(f"{API}/project/script", params=NAME, json={"text": "Mia sells plums in the rain."}))
        with patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text", return_value=self.WRITER) as writer:
            run = self.ok(self.client.post(f"{API}/auto", params=NAME, json={"writer": {"gemini_api_key": "k"}}))["run"]
            self.assertTrue(run["auto"])
            run = self.wait_speech()
        self.assertIsNone(run["error"])
        self.assertEqual((run["stage"], run["status"]), ("speak", "Done."))
        writer.assert_called_once()
        self.assertEqual([call[0] for call in self.calls], ["voices", "speak"])
        project = self.ok(self.client.get(f"{API}/project", params=NAME))
        self.assertEqual(project["script"]["text"], "Mia: Fresh plums, two for one.")
        self.assertTrue(project["speakers"][0]["ready"])
        self.assertIsNotNone(project["result"])
        # Speech went out with the voice Auto just made.
        speech = self.calls[-1][1]
        self.assertTrue(str(speech[2]).endswith(".wav"))

    def test_auto_keeps_a_prepared_script_and_can_save_the_cast(self):
        self.ok(self.client.patch(f"{API}/project/script", params=NAME, json={"text": "Mia sells plums."}))
        with patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text", return_value=self.WRITER):
            self.ok(self.client.post(f"{API}/project/rewrite", params=NAME, json={}))
        self.ok(self.client.patch(f"{API}/project/settings", params=NAME, json={"auto_save_speakers": True}))
        with patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text") as writer:
            self.ok(self.client.post(f"{API}/auto", params=NAME, json={}))
            run = self.wait_speech()
        writer.assert_not_called()
        self.assertIsNone(run["error"])
        self.assertIn('to "Global"', run["message"])
        self.assertEqual(self.ok(self.client.get(f"{API}/project", params=NAME))["speakers"][0]["source"], "saved")

    def test_auto_stops_with_the_writers_reason(self):
        self.ok(self.client.patch(f"{API}/project/script", params=NAME, json={"text": "Mia sells plums."}))
        with patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text",
                   return_value=("", "Prompt enhancement failed: no key", [], "")):
            self.ok(self.client.post(f"{API}/auto", params=NAME, json={}))
            run = self.wait_speech()
        self.assertEqual(run["error"], "The writer stopped: no key")
        self.assertEqual(self.calls, [])
        empty = self.client.post(f"{API}/projects", json={"name": "Empty"})
        self.ok(empty)
        self.assertIn("Script first", self.client.post(f"{API}/auto", params={"name": "Empty"}, json={}).json()["error"])

    def test_interrupting_auto_during_the_rewrite_stops_it_before_the_gpu(self):
        self.ok(self.client.patch(f"{API}/project/script", params=NAME, json={"text": "Mia sells plums."}))
        app = FastAPI()
        install_owner_cookie(app, self.store)
        actions = dataclasses.replace(SoundstageActions.of(self.handlers, interrupt=lambda *args, **kwargs: ""),
                                      generate_soundstage=self.fake_speak)
        install_soundstage_page(app, actions, store=self.store, output_dir=self.root / "outputs",
                                takes_dir=lambda: self.root / "takes", runtime_config=lambda: self.runtime,
                                interrupt=lambda request, family, job_id: "Stopping.")
        self.client = TestClient(app)
        self.client.get(f"{API}/boot")

        def slow_writer(*args, **kwargs):
            time.sleep(0.3)
            return self.WRITER

        with patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text", side_effect=slow_writer):
            self.ok(self.client.post(f"{API}/auto", params=NAME, json={}))
            stopped = self.ok(self.client.post(f"{API}/interrupt", params=NAME))
            self.assertEqual(stopped["message"], "Auto stops when the writer answers.")
            run = self.wait_speech()
        self.assertEqual(run["status"], "Auto interrupted.")
        self.assertEqual(self.calls, [])  # No voices, sounds or speech.

    def test_speech_settings_are_kept_inside_their_ranges(self):
        boot = self.ok(self.client.get(f"{API}/boot"))
        self.assertEqual(boot["ranges"]["parallel"], [1, 32, 1])
        project = self.ok(self.client.patch(f"{API}/project/settings", params=NAME, json={
            "parallel": 99, "retries": 2, "max_frames": 4000, "temperature": 1.3, "top_k": -5}))
        settings = project["settings"]
        self.assertEqual((settings["parallel"], settings["retries"], settings["max_frames"], settings["top_k"]),
                         (32, 2, 4000, 0))
        self.assertIsNone(settings["preset"])  # Custom.
        saved, _ = self.store.soundstage_project("Night Market")
        self.assertEqual((saved["parallel"], saved["temperature"]), (32, 1.3))


class SoundstagePageBatchTests(CastFixture):
    """Batch produce: Auto on several projects in turn, on the same fake GPU work."""

    WRITER = SoundstagePageAutoTests.WRITER

    def project(self, name, text="Mia sells plums in the rain."):
        self.ok(self.client.post(f"{API}/projects", json={"name": name}))
        self.ok(self.client.patch(f"{API}/project/script", params={"name": name}, json={"text": text}))

    def wait_batch(self):
        for _ in range(500):
            batch = self.ok(self.client.get(f"{API}/batch", params={"projects": "false"}))["batch"]
            if batch and not batch["active"]:
                return batch
            time.sleep(0.02)
        self.fail("The batch did not finish.")

    def test_batch_lists_what_auto_would_do_and_produces_each_project_in_turn(self):
        self.ok(self.client.patch(f"{API}/project/script", params=NAME, json={"text": "Mia sells plums."}))
        with patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text", return_value=self.WRITER):
            self.ok(self.client.post(f"{API}/project/rewrite", params=NAME, json={}))
        self.project("Harbor")
        self.ok(self.client.post(f"{API}/projects", json={"name": "Empty"}))
        rows = {row["name"]: row for row in self.ok(self.client.get(f"{API}/batch"))["projects"]}
        self.assertEqual((rows["Night Market"]["prepared"], rows["Night Market"]["voices"]), (True, 1))
        self.assertEqual((rows["Harbor"]["prepared"], rows["Harbor"]["generated"]), (False, False))
        self.assertEqual(rows["Empty"]["lines"], 0)

        with patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text", return_value=self.WRITER) as writer:
            batch = self.ok(self.client.post(f"{API}/batch", json={
                "names": ["Night Market", "Empty", "Harbor"], "writer": {"gemini_api_key": "k"}}))["batch"]
            self.assertTrue(batch["active"])
            self.assertIn("already running", self.client.post(f"{API}/batch", json={"names": ["Harbor"]}).json()["error"])
            batch = self.wait_batch()
        states = {item["name"]: (item["state"], item["detail"]) for item in batch["items"]}
        self.assertEqual(states["Night Market"][0], "done")
        self.assertEqual(states["Empty"][0], "failed")
        self.assertIn("Script first", states["Empty"][1])
        self.assertEqual(states["Harbor"][0], "done")
        writer.assert_called_once()  # Only Harbor needed the writer; Night Market was prepared.
        self.assertIn("k", [*writer.call_args.args, *writer.call_args.kwargs.values()])  # The batch's writer service.
        self.assertEqual([call[0] for call in self.calls], ["voices", "speak", "voices", "speak"])
        rows = {row["name"]: row for row in self.ok(self.client.get(f"{API}/batch"))["projects"]}
        self.assertTrue(rows["Night Market"]["generated"] and rows["Harbor"]["generated"])

    def test_stage_grouped_batch_keeps_engines_resident_across_projects(self):
        self.ok(self.client.patch(f"{API}/project/script", params=NAME, json={"text": "Mia sells plums."}))
        self.project("Harbor")
        self.ok(self.client.post(f"{API}/projects", json={"name": "Empty"}))
        with patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text", return_value=self.WRITER) as writer:
            batch = self.ok(self.client.post(f"{API}/batch", json={
                "names": ["Night Market", "Empty", "Harbor"],
                "strategy": "stage_grouped",
                "writer": {"gemini_api_key": "k"},
            }))["batch"]
            self.assertEqual(batch["strategy"], "stage_grouped")
            batch = self.wait_batch()
        states = {item["name"]: item["state"] for item in batch["items"]}
        self.assertEqual(states["Night Market"], "done")
        self.assertEqual(states["Empty"], "failed")
        self.assertEqual(states["Harbor"], "done")
        self.assertEqual(writer.call_count, 2)
        # Stage-grouped executes all cast/audio jobs across projects before any speech job!
        self.assertEqual([call[0] for call in self.calls], ["voices", "voices", "speak", "speak"])

    def test_a_series_runs_in_chapter_order_and_later_chapters_reuse_saved_voices(self):
        self.ok(self.client.post(f"{API}/library/groups", json={"name": "Saga"}))
        chapters = ["Chapter 10", "Chapter 2"]  # Chapter 10 is the newest, so it lists first by date.
        for name in reversed(chapters):
            self.project(name)
        for name in chapters:
            params = {"name": name}
            self.ok(self.client.patch(f"{API}/project/cast-settings", params=params, json={"speaker_group": "Saga"}))
            self.ok(self.client.patch(f"{API}/project/settings", params=params, json={"auto_save_speakers": True}))
            # Both are prepared before any voice is saved, as in the Workshop.
            with patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text", return_value=self.WRITER):
                self.ok(self.client.post(f"{API}/project/rewrite", params=params, json={}))
        listed = [row["name"] for row in self.ok(self.client.get(f"{API}/batch"))["projects"]]
        self.assertEqual(listed, ["Chapter 2", "Chapter 10", "Night Market"])

        voices = self.handlers.generate_soundstage_voices
        presets = []

        def recording(*values):
            presets.append({name: self.store.soundstage_project(name)[0].get("voice_0_preset") for name in chapters})
            yield from voices(*values)

        self.handlers.generate_soundstage_voices = recording
        self.ok(self.client.post(f"{API}/batch", json={"names": listed[:2]}))
        batch = self.wait_batch()
        self.assertEqual([(item["name"], item["state"]) for item in batch["items"]],
                         [("Chapter 2", "done"), ("Chapter 10", "done")])
        saved = self.store.soundstage_project("Chapter 2")[0]["voice_0_preset"]
        self.assertIn("Saga", saved)
        # Chapter 2 designed Mia; by the time Chapter 10 made its cast, Mia was already its saved voice.
        self.assertNotEqual(presets[0]["Chapter 2"], saved)
        self.assertEqual(presets[1]["Chapter 10"], saved)
        chapter_10 = self.ok(self.client.get(f"{API}/project", params={"name": "Chapter 10"}))["speakers"][0]
        self.assertEqual((chapter_10["source"], chapter_10["saved_name"]), ("saved", "Mia"))

    def test_stopping_the_batch_stops_the_current_project_and_skips_the_rest(self):
        self.ok(self.client.patch(f"{API}/project/script", params=NAME, json={"text": "Mia sells plums."}))
        self.project("Harbor")

        def slow_writer(*args, **kwargs):
            time.sleep(0.3)
            return self.WRITER

        with patch("h3_app.prompt_writers.soundstage.enhance_soundstage_text", side_effect=slow_writer):
            self.ok(self.client.post(f"{API}/batch", json={"names": ["Night Market", "Harbor"]}))
            time.sleep(0.05)
            stopped = self.ok(self.client.post(f"{API}/batch/stop"))
            self.assertIn("rest won't start", stopped["message"])
            batch = self.wait_batch()
        self.assertEqual([item["state"] for item in batch["items"]], ["stopped", "stopped"])
        self.assertIn("Not started", batch["items"][1]["detail"])
        self.assertEqual(self.calls, [])  # No voices, sounds or speech.
        self.assertEqual(self.ok(self.client.post(f"{API}/batch/stop"))["message"], "No batch is running.")

    def test_the_workshop_lists_projects_but_cannot_start_a_batch(self):
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_soundstage_page(app, SoundstageActions.of(self.handlers, interrupt=None), store=self.store,
                                output_dir=self.root / "outputs", takes_dir=lambda: self.root,
                                runtime_config=lambda: self.runtime, gpu=False)
        client = TestClient(app)
        client.get(f"{API}/boot")
        self.assertEqual([row["name"] for row in client.get(f"{API}/batch").json()["projects"]], ["Night Market"])
        self.assertIn("Studio", client.post(f"{API}/batch", json={"names": ["Night Market"]}).json()["error"])
        self.assertIn("Select at least one", self.client.post(f"{API}/batch", json={"names": []}).json()["error"])


class SoundstagePageLibraryTests(CastFixture):
    """Word timing for a mix, managing saved speakers and sounds, and trying new voices."""

    def test_word_timing_is_repaired_from_the_saved_takes(self):
        refused = self.client.post(f"{API}/words", params=NAME)
        self.assertIn("Speak the project first", refused.json()["error"])
        mix = write_wav(self.made / "mix.wav")
        self.store.mark_soundstage_generated("Night Market", str(mix))
        run = self.ok(self.client.post(f"{API}/words", params=NAME))["run"]
        self.assertEqual(run["task"], "words")
        run = self.wait_speech()
        self.assertEqual((run["status"], run["error"]), ("Aligned 1 of 1 takes.", None))
        self.assertEqual(self.calls[-1], ("words", str(mix)))
        self.words_fail = True
        self.ok(self.client.post(f"{API}/words", params=NAME))
        self.assertEqual(self.wait_speech()["error"], "the aligner is not installed")

    def test_a_renamed_saved_speaker_stays_in_use_and_a_deleted_one_is_let_go(self):
        key = self.voiced_mia("Lantern Lane")
        listed = self.ok(self.client.get(f"{API}/library/manage", params={"group": "Lantern Lane"}))
        self.assertEqual([(speaker["name"], speaker["transcript"]) for speaker in listed["speakers"]], [("Mia", "Fresh plums.")])
        self.assertEqual(self.client.get(f"{API}/library/clip", params={"kind": "voice", "key": key}).status_code, 200)
        renamed = self.ok(self.client.post(f"{API}/library/speaker/update", json={
            "key": key, "name": "Mia Chen", "description": "A bright plum seller.", "transcript": "Fresh plums.",
            "project": "Night Market"}))
        self.assertIn("Mia Chen", renamed["message"])
        self.assertEqual(renamed["project"]["speakers"][0]["saved_name"], "Mia Chen")
        self.assertEqual(self.store.soundstage_project("Night Market")[0]["voice_0_preset"], renamed["key"])
        copied = self.ok(self.client.post(f"{API}/library/speaker/copy", json={"key": renamed["key"], "group": "Global"}))
        self.assertIn('to "Global"', copied["message"])
        self.ok(self.client.post(f"{API}/library/speaker/delete", json={"key": renamed["key"], "project": "Night Market"}))
        self.assertEqual(self.store.soundstage_project("Night Market")[0]["voice_0_preset"], UPLOAD_VOICE)
        self.assertEqual(self.ok(self.client.get(f"{API}/library/manage", params={"group": "Lantern Lane"}))["speakers"], [])

    def test_deleting_a_group_lets_go_of_its_voices(self):
        self.voiced_mia("Lantern Lane")
        refused = self.client.post(f"{API}/library/group/delete", json={"group": "Global"})
        self.assertIn("cannot be deleted", refused.json()["error"])
        data = self.ok(self.client.post(f"{API}/library/group/delete", json={"group": "Lantern Lane", "project": "Night Market"}))
        self.assertIn("1 saved speakers", data["message"])
        saved, _ = self.store.soundstage_project("Night Market")
        self.assertEqual((saved["voice_0_preset"], saved["speaker_group"]), (UPLOAD_VOICE, "Global"))
        self.assertNotIn("Lantern Lane", self.ok(self.client.get(f"{API}/library/manage"))["groups"])

    def test_a_saved_sound_is_deleted_and_let_go(self):
        with write_wav(self.root / "rain.wav").open("rb") as handle:
            self.ok(self.client.post(f"{API}/project/slot/upload", params={**NAME, "kind": "sound", "slot": 0},
                                     files={"file": ("rain.wav", handle, "audio/wav")}))
        self.patch_slot("sound", 0, save_name="rain", description="Steady rain")
        self.ok(self.client.post(f"{API}/project/slot/save", params={**NAME, "kind": "sound", "slot": 0}, json={}))
        data = self.ok(self.client.post(f"{API}/library/sound/delete", json={"name": "rain", "project": "Night Market"}))
        self.assertEqual(self.ok(self.client.get(f"{API}/library/manage"))["sounds"], [])
        # The slot lets go of the deleted saved sound and keeps its own clip.
        self.assertEqual(data["project"]["sounds"][0]["source"], "clip")

    def test_trying_new_voices_and_keeping_one(self):
        key = self.voiced_mia()
        before = self.client.get(f"{API}/library/clip", params={"kind": "voice", "key": key}).content
        refused = self.client.post(f"{API}/library/speaker/takes", json={"key": key, "count": 2, "description": "", "transcript": "x"})
        self.assertIn("voice description", refused.json()["error"])
        run = self.ok(self.client.post(f"{API}/library/speaker/takes", json={
            "key": key, "count": 2, "description": "Warmer, slower.", "transcript": "Fresh plums.", "project": "Night Market"}))["takes_run"]
        for _ in range(300):
            run = self.ok(self.client.get(f"{API}/library/takes", params={"run": run["id"]}))["takes_run"]
            if not run["active"]:
                break
            time.sleep(0.02)
        self.assertIsNone(run["error"])
        self.assertEqual(self.calls[-1], ("takes", key, 2, "Qwen3-TTS VoiceDesign"))
        self.assertEqual(len([take for take in run["takes"] if take]), 2)
        self.assertEqual(self.client.get(run["takes"][1]).status_code, 200)
        kept = self.ok(self.client.post(f"{API}/library/speaker/use-take", json={"run": run["id"], "index": 1, "project": "Night Market"}))
        self.assertIn("now uses voice 2", kept["message"])
        after = self.client.get(f"{API}/library/clip", params={"kind": "voice", "key": key}).content
        self.assertNotEqual(before, after)
        listed = self.ok(self.client.get(f"{API}/library/manage"))["speakers"][0]
        self.assertEqual(listed["description"], "Warmer, slower.")

    def test_a_typed_name_takes_the_saved_voice_of_that_name(self):
        self.voiced_mia()
        project = self.ok(self.client.post(f"{API}/project/slots", params={**NAME, "kind": "voice"}, json={"add": True}))
        project = self.patch_slot("voice", 1, save_name="mia")
        second = project["speakers"][1]
        self.assertEqual((second["source"], second["name"], second["ready"]), ("saved", "Mia", True))
        # A speaker with a clip of its own keeps it.
        self.ok(self.client.post(f"{API}/project/slots", params={**NAME, "kind": "voice"}, json={"add": True}))
        with write_wav(self.root / "own.wav").open("rb") as handle:
            self.ok(self.client.post(f"{API}/project/slot/upload", params={**NAME, "kind": "voice", "slot": 2},
                                     files={"file": ("own.wav", handle, "audio/wav")}))
        self.assertEqual(self.patch_slot("voice", 2, save_name="Mia")["speakers"][2]["source"], "clip")


if __name__ == "__main__":
    unittest.main()


class CastVoicesTests(unittest.TestCase):
    def test_voices_carry_the_labels_the_mix_lines_use(self):
        from h3_ui.soundstage.page_cast import cast_voices

        saved = SimpleNamespace(name="Old Tom", description="An elderly man, gravelly.", transcript="")
        data = {"shown_slots": 4, "voice_0_save_name": "Ana", "voice_0_description": " A girl\nof ten. ",
                "voice_1_preset": "Old Tom", "voice_1_description": "stale",
                "voice_2_save_name": "Dr: Who", "voice_2_description": "A woman in her forties.",
                "voice_3_save_name": "Quiet"}
        with patch("h3_app.soundstage.speakers.load_speaker", return_value=saved):
            voices = cast_voices(data, lambda: None)
        # A name lines cannot carry (a colon) keeps the generic label; a speaker without a description is left out.
        self.assertEqual(voices, {"Ana": "A girl of ten.", "Old Tom": "An elderly man, gravelly.",
                                  "Speaker 2": "A woman in her forties."})
