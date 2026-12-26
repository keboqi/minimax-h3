"""Offline mocked integration tests for Gemini Decision across Audio, Podcast, Dubbing, Song, Avatar, Remake, Drama 3, and Studio pages."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from h3_app import catalog, song_brief
from h3_app.config import RuntimeConfig
from h3_app.contracts import GENERATION_FIELDS
from h3_app.soundstage import lint as soundstage_lint
from h3_app.soundstage import visual_decision
from h3_app.dubbing import lip_sync_match, review_checks, voices
from h3_app.jobs import JOBS
from h3_app.llm import decisions
from h3_app.podcast import decision as pod_decision
from h3_app.podcast import music as podcast_music
from h3_app.prompt_writers import song as song_writer
from h3_app.remake import decision as remake_decision
from h3_app.vidu_s3 import decision as vidu_decision
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie

SCORE_LEGEND = {str(i): "" for i in range(5)}


def _score(val: float) -> dict:
    return {"type": "score", "score": float(val), "legend": SCORE_LEGEND}


class AudioDecisionQCTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.c1 = self.root / "cand1.wav"
        self.c2 = self.root / "cand2.wav"
        self.c1.write_bytes(b"RIFF1")
        self.c2.write_bytes(b"RIFF2")

    def test_pick_best_voice_candidate_and_reroll_flag(self):
        from h3_app.audio import decision_qc

        answers = {
            "match_1": _score(2.0),
            "speech_1": _score(2.0),
            "clean_1": {"type": "noul", "noul": 0.6},
            "match_2": _score(4.0),
            "speech_2": _score(4.0),
            "clean_2": {"type": "noul", "noul": 0.95},
            "best": {"type": "choice", "choice": "candidate_2", "confidence": 0.9,
                     "probabilities": {"candidate_1": 0.1, "candidate_2": 0.9}},
        }
        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decision_qc, "write_compact_audio", side_effect=lambda p, *a, **kw: Path(p)), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value=answers):
            winner, meta = decision_qc.pick_best_voice_candidate(
                [self.c1, self.c2],
                description="Warm conversational host",
                preview_text="Hello there",
                language="English",
            )
        self.assertEqual(winner, self.c2)
        self.assertIsNotNone(meta)
        self.assertFalse(meta["needs_reroll"])
        self.assertEqual(meta["winner"]["candidate_index"], 2)

        bad_answers = {
            "match_1": _score(1.0), "speech_1": _score(1.0),
            "clean_1": {"type": "noul", "noul": 0.1},
            "match_2": _score(1.0), "speech_2": _score(1.0),
            "clean_2": {"type": "noul", "noul": 0.1},
            "best": {"type": "choice", "choice": "candidate_1", "probabilities": {"candidate_1": 0.5, "candidate_2": 0.5}},
        }
        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decision_qc, "write_compact_audio", side_effect=lambda p, *a, **kw: Path(p)), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value=bad_answers):
            _, low_meta = decision_qc.pick_best_voice_candidate([self.c1, self.c2], description="Warm")
        self.assertTrue(low_meta["needs_reroll"])

    def test_score_single_take_omits_comparison(self):
        from h3_app.audio import decision_qc

        with (patch.object(decisions, "key_or_none", return_value="k"),
              patch.object(decision_qc, "write_compact_audio", side_effect=lambda path, *a, **kw: path),
              patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("audio")]),
              patch.object(decisions, "decide", return_value={"match_1": _score(4)}) as decide):
            for picker in (decision_qc.pick_best_voice_candidate, decision_qc.pick_best_sfx_take):
                winner, meta = picker([self.c1], description="Bright", score_single=True)
                self.assertEqual(winner, self.c1)
                self.assertIsNotNone(meta["all"][0]["score"])
                self.assertNotIn("best", decide.call_args.args[0])
            speech = decision_qc.evaluate_speech_takes_batch([self.c1], text="Hello", score_single=True)
            self.assertEqual(speech["winner_index"], 0)
            self.assertNotIn("best", decide.call_args.args[0])
            self.assertEqual(decide.call_count, 3)

    def test_background_takes_scored_in_one_decision(self):
        from h3_app.audio import decision_qc

        answers = {"match_1": _score(1), "match_2": _score(4)}
        with (patch.object(decisions, "key_or_none", return_value="k"),
              patch.object(decision_qc, "write_compact_audio", side_effect=lambda path, *a: path),
              patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("audio")]),
              patch.object(decisions, "decide", return_value=answers) as decide):
            winner, meta = decision_qc.pick_best_sfx_take([self.c1, self.c2], prompt="Calm piano", music=True)
        decide.assert_called_once()
        self.assertEqual(winner, self.c2)
        self.assertEqual(meta["variations_evaluated"], 2)

    def test_take_breakdowns_and_loop_join(self):
        from h3_app.audio import decision_qc, pcm

        rate = 24000
        samples = np.linspace(-0.25, 0.25, rate, dtype=np.float32)
        pcm.write_wav(samples, rate, self.c1)
        pcm.write_wav(np.tile(samples, 2), rate, self.c2)
        seen_join = []

        def media(path):
            if Path(path).name.startswith("join_"):
                seen_join.append(pcm.load_audio_file(path, rate))
            return decisions.text("sample")

        answers = {"match_1": _score(3), "match_2": _score(3), "timing_1": _score(2), "timing_2": _score(4),
                   "loop_1": _score(4), "loop_2": _score(1), "identity_1": _score(3), "identity_0": _score(4),
                   "transcription_0": _score(3), "transcription_1": _score(2), "text_0": _score(4)}
        with (patch.object(decisions, "key_or_none", return_value="key"),
              patch.object(decision_qc, "write_compact_audio", side_effect=lambda path, *a, **kw: path),
              patch.object(decision_qc, "encode_compact_array", return_value=self.c1),
              patch.object(decisions, "media_spec", side_effect=media),
              patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("audio")]),
              patch.object(decisions, "decide", return_value=answers) as decide):
            _, voice = decision_qc.pick_best_voice_candidate(
                [self.c1], description="Warm", preview_text="Hello", score_single=True)
            self.assertEqual(voice["winner"]["identity"], 75)
            self.assertEqual(voice["winner"]["transcription"], 50)
            winner, sfx = decision_qc.pick_best_sfx_take([self.c1, self.c2], prompt="Bell", duration_seconds=2)
            self.assertEqual(winner, self.c2)
            self.assertEqual([r["duration_fit"] for r in sfx["all"]], [100, 50])
            self.assertEqual(sfx["winner"]["timing"], 100)
            winner, music = decision_qc.pick_best_sfx_take([self.c1, self.c2], prompt="Piano", music=True)
            self.assertEqual(winner, self.c1)
            self.assertEqual(music["winner"]["loop"], 100)
            self.assertEqual(len(seen_join), 2)
            self.assertGreater(seen_join[0][rate - 1], .24)
            self.assertLess(seen_join[0][rate], -.24)
            speech = decision_qc.evaluate_speech_takes_batch([(samples, rate)], text="Hello", voice_ref=self.c1,
                                                              score_single=True, target_seconds=2)
            row = speech["winner"]
            self.assertEqual((row["identity"], row["transcription"]), (100, 75))
            metrics = {part["label"]: part["score"] for part in row["breakdown"]["metrics"]}
            self.assertEqual(metrics["Dub timing fit"], 50)
            self.assertIn("identity_0", decide.call_args.args[0])
            self.assertIn("transcription_0", decide.call_args.args[0])
            self.assertEqual(decide.call_count, 4)

    def test_same_speaker_lines_share_reference_but_rank_independently(self):
        from h3_app.audio import decision_qc

        takes = [(np.zeros(16000, dtype=np.float32), 16000)] * 3
        lines = [(takes, "Hello", "warm"), (takes, "Goodbye", "quiet")]
        answers = {}
        for n in range(2):
            for i in range(3):
                for metric in ("text", "expr", "transcription", "identity"):
                    answers[f"l{n}_{metric}_{i}"] = _score(4 if i == n else 1)
                answers[f"l{n}_clean_{i}"] = {"type": "noul", "noul": 1}
        with (patch.object(decisions, "key_or_none", return_value="k"),
              patch.object(decision_qc, "write_compact_audio", return_value=self.c1) as reference,
              patch.object(decisions, "decide", return_value=answers) as decide):
            results = decision_qc.evaluate_speech_lines(lines, voice_ref=self.c1)
        reference.assert_called_once()
        decide.assert_called_once()
        questions, blocks = decide.call_args.args
        self.assertEqual(len(questions), 32)
        self.assertEqual(sum(block["type"] == "audio" for block in blocks), 7)
        self.assertEqual([result["winner_index"] for result in results], [0, 1])
        for result in results:
            self.assertEqual(len(result["all"]), 3)
            self.assertEqual(len(result["winner"]["breakdown"]["metrics"]), 5)

    def test_sfx_batch_audit_bgm_and_speech_batch(self):
        from h3_app.audio import decision_qc, music as audio_music

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decision_qc, "write_compact_audio", side_effect=lambda p, *a, **kw: Path(p)), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "fit_0": _score(4.0), "clean_0": {"type": "noul", "noul": 0.9},
                    "fit_1": _score(1.0), "clean_1": {"type": "noul", "noul": 0.2},
                }):
            audit = decision_qc.audit_sfx_clips([("rain", self.c1, "light rain"), ("door", self.c2, "oak slam")])
        self.assertIsNotNone(audit)
        self.assertFalse(audit["pass"])
        self.assertEqual(audit["flagged"], ["door"])

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decision_qc, "write_compact_audio", side_effect=lambda p, *a, **kw: Path(p)), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "mood_fit": _score(4.0),
                    "mix_balance": _score(4.0),
                    "loop_friendly": {"type": "noul", "noul": 0.9},
                    "instrumental_clean": {"type": "noul", "noul": 0.2},
                }):
            bgm = audio_music.evaluate_background_music(self.c1, brief="ambient lo-fi", instrumental=True)
            pod_bgm = podcast_music.evaluate_podcast_music(self.c1, brief="ambient lo-fi", instrumental=True)
        self.assertTrue(bgm["unwanted_vocals"])
        self.assertFalse(bgm["pass"])
        self.assertLessEqual(bgm["score"], 45)
        self.assertEqual(bgm["score"], pod_bgm["score"])

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decision_qc, "write_compact_audio", side_effect=lambda p, *a, **kw: Path(p)), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "text_0": _score(2.0), "expr_0": _score(2.0),
                    "clean_0": {"type": "noul", "noul": 0.8},
                    "text_1": _score(4.0), "expr_1": _score(4.0),
                    "clean_1": {"type": "noul", "noul": 0.95},
                    "best": {"type": "choice", "choice": "take_1", "probabilities": {"take_0": 0.1, "take_1": 0.9}},
                }):
            batch = decision_qc.evaluate_speech_takes_batch([self.c1, self.c2], text="Line to speak", voice_ref=self.c1)
        self.assertEqual(batch["winner_index"], 1)


class PodcastDecisionExtendedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = {
            "language": "en",
            "speakers": {"host_a": {"name": "Alex"}, "host_b": {"name": "Sam"}},
            "scenes": [
                {
                    "scene_id": "sc_01",
                    "title": "Opening",
                    "target_duration_s": 60,
                    "display_script": [{"speaker": "host_a", "text": "Intro hook"}],
                    "haru_cues": {"situation_a": "Alex introduces AI.", "situation_b": "Sam challenges hype."},
                }
            ],
        }

    def test_gate1_three_way_split_and_gate3_dead_air_short_circuit(self):
        answers = {
            "beats_sc_01": _score(3.5),
            "contrast_sc_01": {"type": "noul", "noul": 0.85},
            "haru_ready_lang_sc_01": {"type": "noul", "noul": 0.9},
            "haru_ready_facts_sc_01": {"type": "noul", "noul": 0.25},
            "haru_ready_continuity_sc_01": {"type": "noul", "noul": 0.9},
        }
        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", return_value=answers):
            g1 = pod_decision.evaluate_script_chapters(self.project)
        self.assertFalse(g1["chapters"]["sc_01"]["pass"])
        self.assertIn("concrete shared facts", " ".join(g1["chapters"]["sc_01"]["issues"]).lower())

        silence = np.zeros(24000, dtype=np.float32)
        with patch.object(decisions, "decide") as dec_mock:
            verdict = pod_decision.evaluate_chapter_take(
                self.project,
                self.root,
                0,
                stem_a=silence,
                stem_b=silence,
                transcript="Hello",
                dead_air_stall=True,
                require_key=False,
            )
        dec_mock.assert_not_called()
        self.assertFalse(verdict["pass"])
        self.assertIn("dead_air", verdict["defect_keys"])

    def test_retry_controls_score_chapter_takes_tiebreak_and_live_health(self):
        ctrl_loop = pod_decision.build_retry_controls({"defect_keys": ["repetition_loop", "cut_off"]})
        self.assertLess(ctrl_loop["guidance_scale"], pod_decision.DEFAULT_GUIDANCE_SCALE)
        self.assertGreater(ctrl_loop["temperature_delta"], 0)
        self.assertEqual(ctrl_loop["eop_bias_a"], -0.10)

        ctrl_imbal = pod_decision.build_retry_controls({
            "defect_keys": ["monologue_imbalance"],
            "local_metrics": {"voiced_a_s": 4.0, "voiced_b_s": 22.0},
        })
        self.assertEqual(ctrl_imbal["eop_bias_a"], 0.18)
        self.assertEqual(ctrl_imbal["backchannel_level_a"], "high")

        stem = np.ones(24000, dtype=np.float32) * 0.2
        candidates = [
            {"take_num": 1, "stem_a": stem, "stem_b": stem, "tx": "A: Hi\nB: Hello", "meta": {}},
            {"take_num": 2, "stem_a": stem, "stem_b": stem, "tx": "A: Hi\nB: Hey there!", "meta": {}},
        ]
        verdicts = [
            {"pass": True, "score": 82, "defect_keys": []},
            {"pass": True, "score": 80, "defect_keys": []},
        ]
        with patch.object(pod_decision, "evaluate_chapter_take", side_effect=verdicts), \
                patch.object(decisions, "load_decision_settings", return_value=SimpleNamespace(tier=decisions.TIER_PAID)), \
                patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(pod_decision, "_write_compact_audio", return_value=self.root / "mix.mp3"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "winner": {"type": "choice", "choice": "take_b", "confidence": 0.9,
                               "probabilities": {"take_a": 0.1, "take_b": 0.85, "tie": 0.05}}
                }):
            ranked = pod_decision.score_chapter_takes(self.project, self.root, 0, candidates)
        self.assertEqual(ranked[0]["take_num"], 2)

        dead = pod_decision.evaluate_live_health([], stem_a=np.zeros(4000, dtype=np.float32))
        self.assertTrue(dead["dead_air"])
        self.assertTrue(dead["nudge_needed"])

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", return_value={
                    "is_loop": {"type": "noul", "noul": 0.8},
                    "off_topic": {"type": "noul", "noul": 0.1},
                    "flat_energy": {"type": "noul", "noul": 0.7},
                }):
            health = pod_decision.evaluate_live_health([("A", "1"), ("B", "2"), ("A", "3")], topic="Space")
        self.assertTrue(health["is_loop"])
        self.assertFalse(health["off_topic"])
        self.assertTrue(health["flat_energy"])
        self.assertTrue(health["nudge_needed"])


class DubbingAndSongDecisionTests(unittest.TestCase):
    def test_dubbing_review_checks_non_speech_cues_voices_and_song_style(self):
        qs = review_checks._questions(0, {
            "source": "Bonjour tout le monde ici.", "translation": "Hello everyone around here today.",
            "start": 0.0, "end": 1.8, "speaker": "S1",
        }, "English", False)
        self.assertIn("pacing_0", qs)
        self.assertIn("rush or lag", review_checks._reason(0.9, 0.9, 0.2).lower())

        lines = [
            {"source": "Let's walk outside.", "translation": "Let's walk.", "drama3_text": "[angry] Let's walk.", "start": 0.0, "end": 1.5, "speaker": "S1"},
            {"source": "♪ La la la night sky ♪", "translation": "La la", "start": 1.6, "end": 3.5, "speaker": "S2"},
        ]
        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", return_value={
            "kind_0": {"type": "choice", "choice": "dialogue", "probabilities": {"dialogue": 0.9}},
            "kind_1": {"type": "choice", "choice": "singing", "probabilities": {"singing": 0.92}},
        }):
            flagged = review_checks.detect_non_speech_lines(lines, key="k")
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0]["index"], 1)
        self.assertEqual(flagged[0]["kind"], "singing")

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", return_value={"cue_ok_0": {"type": "noul", "noul": 0.25}}):
            cue_issues = review_checks.audit_drama3_cues(lines, key="k")
        self.assertEqual(cue_issues[0]["index"], 0)

        with TemporaryDirectory() as tmp:
            a1 = Path(tmp) / "l1.wav"
            a2 = Path(tmp) / "l2.wav"
            a1.write_bytes(b"1")
            a2.write_bytes(b"2")
            spk_lines = [
                {"speaker": "S1", "start": 0.0, "end": 5.0, "source": "Line one"},
                {"speaker": "S1", "start": 6.0, "end": 11.0, "source": "Line two"},
            ]
            with patch.object(decisions, "key_or_none", return_value="k"), \
                    patch("h3_app.audio.decision_qc.pick_best_voice_candidate", return_value=(a2, {"winner": {}})):
                idx = voices.pick_speaker_reference_with_decision(
                    spk_lines, "S1", clip_resolver=lambda l: a1 if l["start"] < 1.0 else a2, api_key="k",
                )
        self.assertEqual(idx, 1)

        self.assertEqual(lip_sync_match.DECISION_SNIPPET_FPS, 4)
        self.assertEqual(song_brief.extract_bpm("High energy club track at 128 BPM"), 128)
        self.assertEqual(song_brief.extract_bpm("Warm groove 90-100 bpm"), 95)

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", return_value={
                    "genre": {"type": "choice", "choice": "dance", "probabilities": {"dance": 0.9}},
                    "mood": {"type": "choice", "choice": "energetic", "probabilities": {"energetic": 0.85}},
                    "tempo": {"type": "choice", "choice": "fast", "probabilities": {"fast": 0.9}},
                    "instrumental": {"type": "noul", "noul": 0.1},
                }):
            genre, bpm = song_writer._song_style("upbeat club synth drop", api_key="k")
        self.assertEqual(genre, song_brief.GENRES["dance"])
        self.assertEqual(bpm, 126)


class AvatarRemakeDrama3Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "store")
        self.img = self.root / "portrait.png"
        Image.new("RGB", (64, 64), "red").save(self.img)
        self.vid = self.root / "take.mp4"
        self.vid.write_bytes(b"mp4")
        self.aud = self.root / "voice.wav"
        self.aud.write_bytes(b"RIFF")

    def test_avatar_score_take_and_route(self):
        from h3_app import vidu_s3
        from h3_ui.avatar import AvatarPageServices, install_avatar_page

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch("h3_app.audio.decision_qc.write_compact_audio", side_effect=lambda p, *a, **kw: Path(p)), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "lip_sync": _score(4.0),
                    "identity": _score(3.5),
                    "expression": _score(3.5),
                    "visual_quality": _score(4.0),
                    "clean_take": {"type": "noul", "noul": 0.95},
                }):
            scored = vidu_decision.score_avatar_take(
                self.vid, portrait_path=self.img, audio_path=self.aud, api_key="k", save=True,
            )
        self.assertTrue(scored["pass"])
        self.assertGreaterEqual(scored["score"], 85)

        runtime = SimpleNamespace(
            output_dir=self.root / "out", outputs_dir=self.root / "outs",
            script_dir=self.root, prompt_systems={"Vidu S3 Avatar": Path("p.txt")},
        )
        runtime.output_dir.mkdir(exist_ok=True)
        runtime.outputs_dir.mkdir(exist_ok=True)
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_avatar_page(app, services=AvatarPageServices(runtime=lambda: runtime, free_gpu=lambda: None, gpu=False))
        client = TestClient(app)
        proj = client.post("/avatar/api/projects", json={"name": "Host", "prompt_timeline": [{"prompt": "Wave"}, {"prompt": "Smile"}]}).json()["project"]
        ws_root = self.store.database.parent
        owner_id = [p.name for p in (ws_root / "avatar").iterdir() if p.is_dir()][0]
        proj = vidu_s3.record_take(ws_root, owner_id, proj["id"], video_path=self.vid, variant="mini", resolution="512", duration=5.0, seed=1, width=512, height=512)
        take_id = proj["takes"][0]["id"]

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "seam": _score(3.0),
                    "identity": _score(4.0),
                    "lip_sync": _score(3.5),
                }):
            r = client.post(
                f"/avatar/api/projects/{proj['id']}/score-take",
                json={"take_id": take_id, "beat_index": 1, "seam_only": True, "gemini_api_key": "k"},
            )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.json()["review"]["pass"])

    def test_remake_decision_and_routes(self):
        from h3_ui.remake_page import install_remake_page

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "edit_adherence": _score(4.0),
                    "visual_quality": _score(3.5),
                    "background_preservation": {"type": "noul", "noul": 0.9},
                    "seam_continuity": _score(4.0),
                }):
            win_score = remake_decision.score_remake_window(
                self.vid, carried_frame=self.img, pictures=[self.img], prompt="Swap outfit", window_index=1, save=False,
            )
        self.assertTrue(win_score["pass"])
        self.assertIn("seam", win_score["scores"])

        handlers = MagicMock()
        handlers.deps.runtime_config.return_value = SimpleNamespace(output_dir=self.root / "out")
        handlers.project_data.return_value = {
            "mode": "Swap", "request": "Swap shirt",
            "windows": [{"take": str(self.vid), "pictures": [str(self.img)], "prompt": "Red jacket"}],
        }
        handlers.require_readable.return_value = None
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_remake_page(app, handlers, gpu=False)
        client = TestClient(app)

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "edit_adherence": _score(4.0),
                    "visual_quality": _score(4.0),
                    "background_preservation": {"type": "noul", "noul": 0.9},
                }):
            rs = client.post("/remake/api/window/score", json={
                "selection": {"sha": "abc", "start": 0, "end": 120},
                "window": 0,
                "api_key": "k",
            })
        self.assertEqual(rs.status_code, 200, rs.text)
        self.assertTrue(rs.json()["review"]["pass"])

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(remake_decision, "extract_frame", side_effect=RuntimeError("no ffmpeg")), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "pose_match": {"type": "noul", "noul": 0.85},
                    "scene_compatible": {"type": "noul", "noul": 0.9},
                }):
            ra = client.post("/remake/api/align/verify", json={"video": str(self.vid), "picture": str(self.img), "api_key": "k"})
        self.assertEqual(ra.status_code, 200, ra.text)
        self.assertTrue(ra.json()["verdict"]["aligned"])

    def test_drama3_visual_decision_and_lint(self):
        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "background_preserved": {"type": "noul", "noul": 0.9},
                    "char_0": {"type": "noul", "noul": 0.3},
                }):
            cm = visual_decision.verify_character_matches(self.img, self.img, {"Mei": self.img})
        self.assertFalse(cm["pass"])
        self.assertEqual(cm["flagged"], ["Mei"])

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "role_0": {"type": "choice", "choice": "light_source", "confidence": 0.9,
                               "probabilities": {"light_source": 0.9, "object": 0.1}},
                }):
            roles = visual_decision.verify_region_roles(self.img, [{"label": "lantern", "box": [0.1, 0.2, 0.3, 0.4]}])
        self.assertEqual(roles, {"lantern": "light_source"})

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "fits_scene": {"type": "noul", "noul": 0.85},
                    "balanced": {"type": "noul", "noul": 0.8},
                }):
            eff = visual_decision.audit_effect_stack(self.img, [{"preset": "rain", "mode": "light"}], shot_prompt="Rainy night")
        self.assertTrue(eff["pass"])

        directed_script = '<narrator>[sigh] First sentence.</narrator>\n<narrator>[softly] Second sentence.</narrator>'
        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", return_value={"flat_or_undirected": {"type": "noul", "noul": 0.8}}):
            self.assertTrue(soundstage_lint.needs_direction_with_decision(directed_script, api_key="k"))


class StudioRankingAndMediaRoutesTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "store")

    def test_h3_and_image_rank_routes(self):
        from h3_ui.h3.handlers import H3Handlers, H3Services
        from h3_ui.h3.page import H3PageServices, install_h3_page
        from h3_ui.image.page import ImagePageServices, ImagePageState, install_image_page

        out_dir = self.root / "out"
        out_dir.mkdir()
        v1, v2 = out_dir / "v1.mp4", out_dir / "v2.mp4"
        i1, i2 = out_dir / "i1.png", out_dir / "i2.png"
        v1.write_bytes(b"mp4a")
        v2.write_bytes(b"mp4b")
        Image.new("RGB", (64, 64), "red").save(i1)
        Image.new("RGB", (64, 64), "blue").save(i2)

        runtime = SimpleNamespace(memory_profile="unknown", output_dir=out_dir, outputs_dir=out_dir)
        handlers = H3Handlers(H3Services(runtime_config=lambda: runtime, generate=lambda **kw: iter(()), download_url=None))
        app = FastAPI()
        install_owner_cookie(app, self.store)
        h3_pages = install_h3_page(app, H3PageServices(
            root=lambda: self.root / "h3_pages", resolve=handlers.resolve_request_settings,
            describe=handlers.describe_settings, enhance=lambda *a, **k: ("", ""),
        ))
        client = TestClient(app)
        client.get("/h3/api/boot")
        owner = next(iter([p.name for p in (self.root / "h3_pages").iterdir() if p.is_dir()]))
        st = h3_pages.load(owner)
        st["results"] = [str(v1), str(v2)]
        st["prompt"] = "Ocean waves"
        h3_pages.save(owner, st)

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "winner": {"type": "choice", "choice": "take_1", "confidence": 0.9,
                               "probabilities": {"take_0": 0.1, "take_1": 0.9}},
                    "pass_0": {"type": "noul", "noul": 0.8}, "pass_1": {"type": "noul", "noul": 0.9},
                }):
            r_h3 = client.post("/h3/api/takes/rank", json={"paths": [str(v1), str(v2)], "gemini_api_key": "k"})
        self.assertEqual(r_h3.status_code, 200, r_h3.text)
        self.assertEqual(r_h3.json()["ranking"]["winner_index"], 1)

        img_pages = ImagePageState(ImagePageServices(
            root=lambda: self.root / "img_pages",
            fields={}, job_fields=(), presets={},
            suggest=lambda *a: ("", ""),
        ))
        app_img = FastAPI()
        install_owner_cookie(app_img, self.store)
        install_image_page(app_img, img_pages)
        c_img = TestClient(app_img)
        c_img.get("/image/api/boot")
        img_owner = next(iter([p.name for p in (self.root / "img_pages").iterdir() if p.is_dir()]))
        ist = img_pages.load(img_owner)
        ist["results"] = [str(i1), str(i2)]
        ist["prompt"] = "Red vs blue"
        img_pages.save(img_owner, ist)

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "winner": {"type": "choice", "choice": "take_0", "confidence": 0.9,
                               "probabilities": {"take_0": 0.85, "take_1": 0.15}},
                    "pass_0": {"type": "noul", "noul": 0.95}, "pass_1": {"type": "noul", "noul": 0.8},
                }):
            r_img = c_img.post("/image/api/rank", json={"gemini_api_key": "k"})
        self.assertEqual(r_img.status_code, 200, r_img.text)
        self.assertEqual(r_img.json()["ranking"]["winner_index"], 0)

    def test_storyboard_rank_takes_and_continuity_audit_and_media_routes(self):
        from h3_app import storyboard as sb
        from h3_ui.storyboard.handlers import StoryboardHandlers, StoryboardServices
        from h3_ui.storyboard.page import install_storyboard_page
        from tests.test_media_page import FakeController, FakeIndex
        from h3_ui.media.page import MediaPageServices, MediaPageState, install_media_page

        runtime = RuntimeConfig(
            script_dir=self.root, comfy_url="http://comfy", comfy_dir=self.root / "comfy",
            models_config=self.root / "models.json", outputs_dir=self.root / "outputs",
        )
        runtime.output_dir.mkdir(parents=True, exist_ok=True)
        service = sb.StoryboardService(self.store, lambda: runtime)
        handlers = StoryboardHandlers(StoryboardServices(
            service=lambda: service, generate_take=lambda *a: iter(()),
            request_defaults=lambda: {name: catalog.UI_DEFAULTS.get(name, "") for name in GENERATION_FIELDS},
            publish=lambda p, m: None,
        ))
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_storyboard_page(app, handlers, gpu=False)
        client = TestClient(app)

        board = client.post("/storyboard/api/boards", json={"name": "Test", "story": "Scene 1.\n\n---\n\nScene 2."}).json()
        bid = board["id"]
        sc1, sc2 = board["scenes"][0]["id"], board["scenes"][1]["id"]
        c1 = runtime.output_dir / "sc1_a.mp4"
        c2 = runtime.output_dir / "sc1_b.mp4"
        c3 = runtime.output_dir / "sc2_a.mp4"
        for f in (c1, c2, c3):
            f.write_bytes(b"mp4")
        loaded = service.load("owner", bid)
        loaded["takes"] = {
            "t1": {"id": "t1", "video": str(c1), "current": True},
            "t2": {"id": "t2", "video": str(c2), "current": True},
            "t3": {"id": "t3", "video": str(c3), "current": True},
        }
        loaded["scenes"][0]["takes"] = ["t1", "t2"]
        loaded["scenes"][0]["in_use"] = "t1"
        loaded["scenes"][1]["takes"] = ["t3"]
        loaded["scenes"][1]["in_use"] = "t3"
        service.save("owner", bid, loaded)

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "winner": {"type": "choice", "choice": "take_1", "confidence": 0.9,
                               "probabilities": {"take_0": 0.1, "take_1": 0.9}},
                    "pass_0": {"type": "noul", "noul": 0.7}, "pass_1": {"type": "noul", "noul": 0.9},
                }):
            r_rank = client.post(f"/storyboard/api/boards/{bid}/scenes/{sc1}/rank-takes", json={"gemini_api_key": "k"})
        self.assertEqual(r_rank.status_code, 200, r_rank.text)
        self.assertEqual(r_rank.json()["ranking"]["winner_take_id"], "t2")

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "identity_0": {"type": "noul", "noul": 0.9},
                    "lighting_0": {"type": "noul", "noul": 0.85},
                    "wardrobe_0": {"type": "noul", "noul": 0.8},
                    "transition_0": {"type": "noul", "noul": 0.88},
                }):
            r_aud = client.post(f"/storyboard/api/boards/{bid}/audit-continuity", json={"gemini_api_key": "k"})
        self.assertEqual(r_aud.status_code, 200, r_aud.text)
        self.assertTrue(r_aud.json()["continuity"]["overall_ok"])
        self.assertEqual(r_aud.json()["continuity"]["pairs"][0]["from_scene_id"], sc1)

        ctrl = FakeController(self.root / "lib")
        p_a = ctrl.add("Image", "sunny_beach.png", b"\x89PNGa")
        p_b = ctrl.add("Image", "rain_city.png", b"\x89PNGb")
        Image.new("RGB", (32, 32), "yellow").save(p_a)
        Image.new("RGB", (32, 32), "gray").save(p_b)

        class WideIndex(FakeIndex):
            def inventory(self, mode, query="", favorite=False, *, limit=None, engine="", sort="newest"):
                paths = [p_b, p_a]
                records = tuple({"path": str(path), "favorite": 0} for path in paths)
                return SimpleNamespace(paths=tuple(paths), records=records, total=len(paths), kind=mode)

        m_pages = MediaPageState(MediaPageServices(
            controller=ctrl, index=lambda: WideIndex(ctrl), set_as=lambda: None, enhance=False,
        ))
        m_app = FastAPI()
        install_owner_cookie(m_app, self.store)
        install_media_page(m_app, m_pages)
        m_client = TestClient(m_app)

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", return_value={
                    "rel_0": _score(0.5),
                    "rel_1": _score(4.0),
                }):
            sem = m_client.get("/media/api/items", params={"mode": "Image", "query": "beach", "semantic": "true"})
        self.assertEqual(sem.status_code, 200, sem.text)
        self.assertTrue(sem.json()["semantic"])
        self.assertEqual(sem.json()["items"][0]["name"], "sunny_beach.png")

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "tag_shot": {"type": "choice", "choice": "wide shot", "probabilities": {"wide shot": 0.9}},
                }):
            rev_sync = m_client.post("/media/api/review", json={
                "mode": "Image", "path": str(p_a), "tag_only": True, "sync": True, "gemini_api_key": "k",
            })
        self.assertEqual(rev_sync.status_code, 200, rev_sync.text)
        self.assertIn("wide shot", rev_sync.json()["review"]["tags"])

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]), \
                patch.object(decisions, "decide", return_value={
                    "winner": {"type": "choice", "choice": "a", "confidence": 0.9,
                               "probabilities": {"a": 0.9, "b": 0.1}},
                    "fidelity": {"type": "choice", "choice": "a", "confidence": 0.85, "probabilities": {"a": 0.85}},
                    "quality": {"type": "choice", "choice": "a", "confidence": 0.85, "probabilities": {"a": 0.85}},
                }):
            cmp_r = m_client.post("/media/api/compare/evaluate", json={
                "mode": "Image", "path_a": str(p_a), "path_b": str(p_b), "gemini_api_key": "k",
            })
        self.assertEqual(cmp_r.status_code, 200, cmp_r.text)
        self.assertEqual(cmp_r.json()["comparison"]["winner"], "a")


class ContextAndScheduleCustomTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.vid = self.root / "clip.mp4"
        self.vid.write_bytes(b"mp4")
        self.img = self.root / "frame.png"
        self.img.write_bytes(b"\x89PNG")

    def test_run_queues_propagates_session_owner_context_to_worker_thread(self):
        from h3_app.llm import gemini
        from h3_ui.page_queue import QueueItem, QueueMessages, RunQueue, RunQueues

        seen_keys: list[str | None] = []

        class ProbeQueues(RunQueues):
            working = ("running",)
            thread_name = "probe-queue"

            def process(self, queue: RunQueue, item: QueueItem) -> None:
                item.state = "running"
                seen_keys.append(decisions.key_or_none(""))
                item.state = "done"

        owner = "owner-queue-ctx-test"
        gemini.set_session_key(owner, "AIzaQueueSessionKey999")
        self.addCleanup(gemini.clear_session_key, owner)
        with patch.dict(os.environ, {"H3_DECISION": "1", "GEMINI_API_KEY": "", "GEMINI_FREE_API_KEY": ""}, clear=False):
            q = ProbeQueues(QueueMessages("b", "i", "s", "p", "a", "n"), None)
            run_q = q.start(owner, [QueueItem("b1", "Board 1")], None)
            for _ in range(100):
                if run_q.finished_at is not None:
                    break
                time.sleep(0.02)
        self.assertEqual(seen_keys, ["AIzaQueueSessionKey999"])

    def test_schedule_custom_and_unified_sidecar_keys_for_remake_and_avatar(self):
        from h3_app import media_review

        with patch.object(decisions, "key_or_none", return_value="k"),                 patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]),                 patch.object(decisions, "decide", return_value={
                    "edit_adherence": _score(4.0),
                    "visual_quality": _score(3.5),
                    "background_preservation": {"type": "noul", "noul": 0.9},
                }):
            queued = remake_decision.schedule_remake_window_review(
                self.vid, source_clip=self.vid, pictures=[self.img], prompt="Swap coat", window_index=2,
            )
            self.assertTrue(queued)
            for _ in range(100):
                if (media_review.read(self.vid) or {}).get("status") == media_review.DONE:
                    break
                time.sleep(0.02)
        pub = media_review.public(self.vid)
        self.assertEqual(pub["status"], media_review.DONE)
        self.assertTrue(pub["pass"])
        self.assertEqual(pub["window_index"], 2)

        # Re-saving a plain media review cleans up window_index/pass cleanly without stale keys.
        media_review.save_decision(self.vid, {"status": media_review.DONE, "fit": 80, "label": "Good fit", "tags": []})
        pub2 = media_review.public(self.vid)
        self.assertNotIn("window_index", pub2)
        self.assertNotIn("pass", pub2)


class BatchedPodcastAndWaveformQcTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_podcast_score_chapter_takes_batches_all_takes_and_tiebreak_in_one_call(self):
        project = {
            "title": "AI Audio Deep Dive",
            "language": "en",
            "speakers": {
                "host_a": {"name": "Alex", "speaking_style": "Warm curious host"},
                "host_b": {"name": "Sam", "speaking_style": "Sharp technical co-host"},
            },
            "scenes": [{
                "scene_id": "sc_01",
                "title": "Opening",
                "target_duration_s": 60,
                "first_speaker": "host_a",
                "display_script": [
                    {"speaker": "host_a", "text": "Welcome to the show today."},
                    {"speaker": "host_b", "text": "Glad to unpack real-time audio models with you."},
                ],
                "haru_cues": {"situation_a": "Open warmly.", "situation_b": "Respond briskly."},
            }],
        }
        # Clean synthetic alternating stereo stems (4s @ 24kHz) so local_chapter_qc passes cleanly.
        sr = 24000
        stem_a = np.zeros(sr * 4, dtype=np.float32)
        stem_b = np.zeros(sr * 4, dtype=np.float32)
        stem_a[:sr * 2] = 0.18
        stem_b[sr * 2:] = 0.18
        tx = {
            "host_a": "Welcome everyone to our podcast episode about low latency audio architecture.",
            "host_b": "Thanks Alex, the full duplex streaming design changes how natural turns feel.",
        }
        candidates = [
            {"take_num": 1, "stem_a": stem_a, "stem_b": stem_b, "tx": tx, "meta": {}},
            {"take_num": 2, "stem_a": stem_a, "stem_b": stem_b, "tx": tx, "meta": {}},
            {"take_num": 3, "stem_a": stem_a, "stem_b": stem_b, "tx": tx, "meta": {}},
        ]

        def single_batch_reply(questions, _blocks, **_kw):
            out = {}
            for k in (1, 2, 3):
                val = 3.2 if k in (1, 2) else 2.2
                for metric in ("beat_coverage", "natural_flow", "voice_fidelity", "ending_clean", "overall"):
                    out[f"{metric}_{k}"] = _score(val)
                for defect in ("repetition_loop", "language_drift", "monologue_imbalance", "audio_artifacts"):
                    out[f"{defect}_{k}"] = {"type": "noul", "noul": 0.08}
            out["winner"] = {
                "type": "choice",
                "choice": "take_2",
                "confidence": 0.86,
                "probabilities": {"take_1": 0.12, "take_2": 0.80, "take_3": 0.04, "tie": 0.04},
            }
            return out

        fake_mp3 = self.root / "compact.mp3"
        fake_mp3.write_bytes(b"ID3" + b"\x00" * 256)
        with patch.object(decisions, "key_or_none", return_value="k"),                 patch.object(pod_decision, "_write_compact_audio", return_value=fake_mp3),                 patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("shared")]),                 patch.object(decisions, "decide", side_effect=single_batch_reply) as decide_mock:
            ranked = pod_decision.score_chapter_takes(project, self.root, 0, candidates)

        # All 3 takes + inline tie-break answered in ONE Gemini Decision request (instead of 4)!
        self.assertEqual(decide_mock.call_count, 1)
        self.assertEqual(ranked[0]["take_num"], 2)
        self.assertTrue(ranked[0]["decision"]["pass"])
        self.assertFalse(ranked[2]["decision"]["pass"] and ranked[2]["decision"]["score"] > 60)

    def test_speech_takes_batch_accepts_in_memory_waveform_arrays(self):
        from h3_app.audio import decision_qc

        w1 = (np.ones(8000, dtype=np.float32) * 0.1, 16000)
        w2 = (np.ones(8000, dtype=np.float32) * 0.15, 16000)
        fake_mp3 = self.root / "arr.mp3"
        fake_mp3.write_bytes(b"ID3")
        with patch.object(decisions, "key_or_none", return_value="k"),                 patch.object(decision_qc, "encode_compact_array", return_value=fake_mp3) as enc_mock,                 patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("x")]),                 patch.object(decisions, "decide", return_value={
                    "text_0": _score(2.0), "expr_0": _score(2.0), "clean_0": {"type": "noul", "noul": 0.4},
                    "text_1": _score(4.0), "expr_1": _score(3.8), "clean_1": {"type": "noul", "noul": 0.95},
                    "best": {"type": "choice", "choice": "take_1", "confidence": 0.9,
                             "probabilities": {"take_0": 0.1, "take_1": 0.9}},
                }):
            res = decision_qc.evaluate_speech_takes_batch([w1, w2], text="Hello world")
        self.assertEqual(enc_mock.call_count, 2)
        self.assertEqual(res["winner_index"], 1)


class MediaSemanticPoolAndCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_two_stage_semantic_pool_finds_older_catalog_item_and_caches_by_version(self):
        from h3_ui.media.state import MediaPageServices, MediaPageState

        files = []
        for idx in range(65):
            name = "vintage_lighthouse_storm.png" if idx == 64 else f"recent_item_{idx:02d}.png"
            p = self.root / name
            p.write_bytes(b"\x89PNG")
            files.append(p)

        class FakeCtrl:
            def refresh_media_page(self, mode, limit, paths):
                chosen = list(paths.paths)[:limit]
                items = [(p, f"Caption for {p.stem}") for p in chosen]
                return SimpleNamespace(paths=chosen, items=items, total=paths.total, next_cursor=None, status="Ready")

        class DeepIndex:
            def __init__(self):
                self.versions = {"Image": 1}

            def summary(self):
                return {"Image": len(files), "Video": 0, "Audio": 0}, {"Image": ["Flux"]}

            def inventory(self, mode, query="", favorite=False, *, limit=50, engine="", sort="newest"):
                q = (query or "").strip().lower()
                matched = [p for p in files if (not q or q in p.name.lower())][: (limit or len(files))]
                recs = tuple({"path": str(p), "favorite": 0} for p in matched)
                return SimpleNamespace(paths=tuple(matched), records=recs, total=len(files), kind=mode)

        idx_obj = DeepIndex()
        state = MediaPageState(MediaPageServices(controller=FakeCtrl(), index=lambda: idx_obj, enhance=False))

        def score_reply(questions, _text, **_kw):
            out = {}
            for qk in questions:
                num = int(qk.split("_", 1)[1])
                # Stage 1 puts the lexical match (files[64], vintage_lighthouse_storm.png) at index 0!
                out[qk] = _score(4.0 if num == 0 else 0.5)
            return out

        with patch.object(decisions, "key_or_none", return_value="k"),                 patch.object(decisions, "decide", side_effect=score_reply) as decide_mock:
            first = state.items("Image", "lighthouse", False, "", "newest", 10, semantic=True)
            second = state.items("Image", "lighthouse", False, "", "newest", 10, semantic=True)
            self.assertEqual(decide_mock.call_count, 1)  # Second call served from LRU cache!
            self.assertTrue(first["semantic"])
            self.assertEqual(len(first["items"]), 10)
            self.assertEqual(first["items"][0]["name"], "vintage_lighthouse_storm.png")
            self.assertEqual(second["items"][0]["name"], "vintage_lighthouse_storm.png")
            self.assertTrue(first["more"])

            # Bumping catalog version invalidates the semantic cache cleanly.
            idx_obj.versions["Image"] = 2
            state.items("Image", "lighthouse", False, "", "newest", 10, semantic=True)
            self.assertEqual(decide_mock.call_count, 2)


if __name__ == "__main__":
    unittest.main()
