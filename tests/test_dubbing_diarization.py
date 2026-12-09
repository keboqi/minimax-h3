"""Tests for optional Pyannote speaker diarization + WeSpeaker voice identity + overlap separation."""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

import h3_requirements
from h3_app.audio import speakers as voice_library, transcribe as audio_transcribe
from h3_app.dubbing import (
    cohere_transcribe,
    diarization,
    diarization_worker,
    pipeline,
    session as sessions,
    tools,
    voices,
)
from h3_ui.dubbing import page_payloads, presenters


def _tone_wav(path: Path, seconds: float = 4.0, rate: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(rate * seconds)
    t = np.linspace(0.0, seconds, count, endpoint=False)
    samples = (0.15 * np.sin(2.0 * math.pi * 440.0 * t) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
    return path


def _unit(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def _make_runtime(root: Path):
    return SimpleNamespace(
        script_dir=root,
        comfy_dir=root / "ComfyUI",
        outputs_dir=root / "outputs",
        output_dir=root / "outputs",
        generation_timeout=300,
    )


class TestDiarizationWorkerHelpers(unittest.TestCase):
    def test_detect_overlaps_and_solo_spans(self):
        turns = [
            {"start": 0.0, "end": 4.0, "speaker": "SPEAKER_00"},
            {"start": 2.5, "end": 6.0, "speaker": "SPEAKER_01"},
            {"start": 5.5, "end": 8.0, "speaker": "SPEAKER_02"},
        ]
        overlaps = diarization_worker.detect_overlaps(turns)
        self.assertEqual(
            overlaps,
            [
                {"start": 2.5, "end": 4.0, "speakers": ["SPEAKER_00", "SPEAKER_01"]},
                {"start": 5.5, "end": 6.0, "speakers": ["SPEAKER_01", "SPEAKER_02"]},
            ],
        )
        solo_0 = diarization_worker.solo_spans_for(turns, "SPEAKER_00", overlaps)
        solo_1 = diarization_worker.solo_spans_for(turns, "SPEAKER_01", overlaps)
        solo_2 = diarization_worker.solo_spans_for(turns, "SPEAKER_02", overlaps)
        self.assertEqual(solo_0, [(0.0, 2.5)])
        self.assertEqual(solo_1, [(4.0, 5.5)])
        self.assertEqual(solo_2, [(6.0, 8.0)])

    def test_derive_exclusive_turns_resolves_overlaps(self):
        turns = [
            {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
            {"start": 2.0, "end": 5.0, "speaker": "SPEAKER_01"},
        ]
        excl = diarization_worker.derive_exclusive_turns(turns)
        self.assertEqual(
            excl,
            [
                {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
                {"start": 3.0, "end": 5.0, "speaker": "SPEAKER_01"},
            ],
        )

    def test_parse_nemotron_segments_and_logit_guided_exclusive_turns(self):
        raw_segments = [
            {"Speaker": 0, "Start": 0.0, "End": 2.0},
            {"Speaker": 1, "Start": 1.0, "End": 3.0},
        ]
        turns = diarization_worker.parse_nemotron_segments(raw_segments, duration=3.5)
        self.assertEqual(
            turns,
            [
                {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
                {"start": 1.0, "end": 3.0, "speaker": "SPEAKER_01"},
            ],
        )
        # During the 1.0-2.0s overlap, channel 1 has much stronger logits than channel 0!
        logits = [[5.0, -5.0] for _ in range(100)] + [[0.2, 4.5] for _ in range(100)] + [[-5.0, 5.0] for _ in range(100)]
        excl = diarization_worker.derive_exclusive_turns_from_logits(turns, logits)
        self.assertEqual(
            excl,
            [
                {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
                {"start": 1.0, "end": 3.0, "speaker": "SPEAKER_01"},
            ],
        )

    def test_requirements_fingerprint_and_install_commands(self):
        fp = h3_requirements.diarization_fingerprint()
        self.assertEqual(len(fp), 64)
        cmds = h3_requirements.diarization_install_commands(Path("/opt/h3/diarization-venv"))
        self.assertEqual(cmds[0][:2], ["uv", "venv"])
        self.assertTrue(any(h3_requirements.COHERE_TRANSCRIBE_TRANSFORMERS_REF in part for cmd in cmds for part in cmd))
        self.assertTrue(any("pyannote.audio>=4.0,<5" in part for cmd in cmds for part in cmd))
        self.assertTrue(any("Nemotron3DiarizationProcessor" in part and "Pipeline" in part for cmd in cmds for part in cmd))


class TestWordAttributionAndLines(unittest.TestCase):
    def test_attribute_words_uses_exclusive_turns_and_builds_speaker_lines(self):
        raw = {
            "turns": [
                {"start": 0.0, "end": 2.2, "speaker": "SPEAKER_01"},
                {"start": 2.0, "end": 4.2, "speaker": "SPEAKER_00"},
            ],
            "exclusive_turns": [
                {"start": 0.0, "end": 2.1, "speaker": "SPEAKER_01"},
                {"start": 2.1, "end": 4.2, "speaker": "SPEAKER_00"},
            ],
            "duration": 4.5,
        }
        diar = diarization.canonicalize_diarization(raw)
        # First-appearance ordering maps SPEAKER_01 -> speaker1, SPEAKER_00 -> speaker2.
        self.assertEqual(diar["turns"][0]["speaker"], "speaker1")
        self.assertEqual(diar["turns"][1]["speaker"], "speaker2")
        self.assertEqual(len(diar["overlaps"]), 1)

        words = [
            {"text": "Hello", "start": 0.2, "end": 0.6},
            {"text": "there.", "start": 0.7, "end": 1.4},
            {"text": "General", "start": 2.3, "end": 2.8},
            {"text": "Kenobi!", "start": 2.9, "end": 3.6},
        ]
        attributed = diarization.attribute_words(words, diar["turns"], diar["exclusive_turns"])
        self.assertEqual([w["speaker"] for w in attributed], ["speaker1", "speaker1", "speaker2", "speaker2"])

        lines = diarization.words_to_speaker_lines(attributed)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["speaker"], "speaker1")
        self.assertEqual(lines[0]["source"], "Hello there.")
        self.assertEqual(lines[1]["speaker"], "speaker2")
        self.assertEqual(lines[1]["source"], "General Kenobi!")

    def test_words_to_speaker_lines_preserves_simultaneous_overlaps_and_splits_turns(self):
        # Speaker 1 talks continuously 0-4s while Speaker 2 overlaps at 1.5-3.0s.
        # Then Speaker 2 takes a solo turn 4.5-6.0s before Speaker 1 replies at 6.2-7.0s.
        words = [
            {"text": "I", "start": 0.1, "end": 0.4, "speaker": "Alice"},
            {"text": "was", "start": 0.5, "end": 0.9, "speaker": "Alice"},
            {"text": "saying", "start": 1.0, "end": 1.6, "speaker": "Alice"},
            {"text": "Wait", "start": 1.5, "end": 2.0, "speaker": "Bob"},
            {"text": "something", "start": 1.7, "end": 2.4, "speaker": "Alice"},
            {"text": "stop!", "start": 2.1, "end": 2.8, "speaker": "Bob"},
            {"text": "important", "start": 2.5, "end": 3.2, "speaker": "Alice"},
            {"text": "Listen", "start": 4.5, "end": 5.0, "speaker": "Bob"},
            {"text": "please.", "start": 5.1, "end": 5.8, "speaker": "Bob"},
            {"text": "Fine.", "start": 6.2, "end": 6.9, "speaker": "Alice"},
        ]
        lines = diarization.words_to_speaker_lines(words)
        self.assertEqual(
            [(l["speaker"], l["source"]) for l in lines],
            [
                ("Alice", "I was saying something important"),
                ("Bob", "Wait stop!"),
                ("Bob", "Listen please."),
                ("Alice", "Fine."),
            ],
        )


class TestWeSpeakerIdentityAndMatching(unittest.TestCase):
    def test_registered_character_matching_and_persistent_identity_across_scenes(self):
        alice_vec = _unit([1.0, 0.0, 0.0, 0.0])
        bob_vec = _unit([0.0, 1.0, 0.0, 0.0])
        charlie_vec = _unit([0.0, 0.0, 1.0, 0.0])

        registered = {
            "Alice": {"name": "Alice", "group": "Global", "key": "Alice", "embedding": alice_vec},
        }
        empty_bank = {
            "scope": "episode1",
            "model": diarization_worker.WESPEAKER_MODEL_ID,
            "next_index": 1,
            "identities": {},
        }

        # Scene 1: Alice (registered) + Bob (unregistered -> enrolled as speaker1)
        scene1_clusters = {
            "speaker1": _unit([0.96, 0.12, 0.0, 0.0]),
            "speaker2": _unit([0.05, 0.98, 0.05, 0.0]),
        }
        map1, desc1, matched1, bank1 = diarization.resolve_speaker_identities(
            scene1_clusters,
            all_clusters=["speaker1", "speaker2"],
            registered_voices=registered,
            bank=empty_bank,
        )
        self.assertEqual(map1["speaker1"], "Alice")
        self.assertEqual(map1["speaker2"], "speaker1")
        self.assertEqual(matched1["Alice"]["source"], "registered")
        self.assertIn("Alice", desc1["Alice"])
        self.assertIn("speaker1", bank1["identities"])

        # Scene 2: Bob speaks FIRST (raw speaker1), Charlie is NEW (raw speaker2), Alice speaks THIRD (raw speaker3)
        scene2_clusters = {
            "speaker1": _unit([0.03, 0.97, 0.08, 0.0]),
            "speaker2": _unit([0.0, 0.05, 0.99, 0.0]),
            "speaker3": _unit([0.95, 0.0, 0.10, 0.0]),
        }
        map2, desc2, matched2, bank2 = diarization.resolve_speaker_identities(
            scene2_clusters,
            all_clusters=["speaker1", "speaker2", "speaker3"],
            registered_voices=registered,
            bank=bank1,
        )
        # Bob retains persistent speaker1, Charlie gets speaker2, Alice matches registered Alice!
        self.assertEqual(map2["speaker1"], "speaker1")
        self.assertEqual(map2["speaker2"], "speaker2")
        self.assertEqual(map2["speaker3"], "Alice")
        self.assertEqual(matched2["speaker1"]["source"], "persistent")
        self.assertEqual(matched2["speaker1"]["scenes"], 2)
        self.assertEqual(matched2["Alice"]["source"], "registered")
        self.assertEqual(set(bank2["identities"]), {"speaker1", "speaker2"})

    def test_unembedded_cluster_does_not_collide_with_remapped_speaker(self):
        bob_vec = _unit([0.0, 1.0, 0.0, 0.0])
        bank = {
            "scope": "show",
            "model": diarization_worker.WESPEAKER_MODEL_ID,
            "next_index": 2,
            "identities": {
                "speaker1": {"embedding": bob_vec, "scenes": 1, "updated": 1.0},
            },
        }
        # speaker2 has Bob's embedding (maps to speaker1), while speaker1 had no embedding!
        mapping, _desc, _matched, _bank = diarization.resolve_speaker_identities(
            {"speaker2": bob_vec},
            all_clusters=["speaker1", "speaker2"],
            bank=bank,
        )
        self.assertEqual(mapping["speaker2"], "speaker1")
        self.assertNotEqual(mapping["speaker1"], "speaker1")

    def test_overlap_stem_matching_via_wespeaker(self):
        alice = _unit([1.0, 0.0, 0.0, 0.0])
        bob = _unit([0.0, 1.0, 0.0, 0.0])
        stems = [
            _unit([0.08, 0.96, 0.0, 0.0]),  # stem 0 -> Bob
            _unit([0.95, 0.05, 0.0, 0.0]),  # stem 1 -> Alice
        ]
        assigned = diarization.match_stems_to_speakers(("Alice", "Bob"), {"Alice": alice, "Bob": bob}, stems)
        self.assertEqual(assigned, {"Bob": 0, "Alice": 1})

        # Ambiguous noisy stems with identical embeddings are cleanly rejected.
        ambiguous = diarization.match_stems_to_speakers(
            ("Alice", "Bob"),
            {"Alice": alice, "Bob": bob},
            [_unit([0.7, 0.7, 0.0, 0.0]), _unit([0.7, 0.7, 0.0, 0.0])],
        )
        self.assertEqual(ambiguous, {})


class TestOverlapSeparationAndPipelines(unittest.TestCase):
    def test_separate_and_transcribe_overlaps_replaces_mixed_words_with_isolated_speakers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = _make_runtime(root)
            wav = _tone_wav(root / "dialogue.wav", seconds=6.0)
            alice_vec = _unit([1.0, 0.0, 0.0, 0.0])
            bob_vec = _unit([0.0, 1.0, 0.0, 0.0])
            diar = {
                "turns": [
                    {"start": 0.0, "end": 4.0, "speaker": "Alice"},
                    {"start": 2.0, "end": 5.5, "speaker": "Bob"},
                ],
                "overlaps": [{"start": 2.0, "end": 4.0, "speakers": ["Alice", "Bob"]}],
                "activity": {"Alice": [[0.0, 4.0]], "Bob": [[2.0, 5.5]]},
                "embeddings": {"Alice": alice_vec, "Bob": bob_vec},
                "duration": 6.0,
            }
            base_words = [
                {"text": "Start", "start": 0.2, "end": 0.8, "speaker": "Alice"},
                {"text": "garbled", "start": 2.4, "end": 3.5, "speaker": "Alice"},
                {"text": "End.", "start": 4.5, "end": 5.1, "speaker": "Bob"},
            ]

            def fake_tools_run(op, payload, *_a, **_kw):
                if op == "separate_overlap":
                    stems = []
                    for win_path in payload["windows"]:
                        p0 = _tone_wav(Path(win_path).with_suffix(".s0.wav"), seconds=4.0)
                        p1 = _tone_wav(Path(win_path).with_suffix(".s1.wav"), seconds=4.0)
                        stems.append([str(p0), str(p1)])
                    return {"stems": stems}
                if op == "transcribe_stems":
                    # Window starts at 1.0s (2.0 - 1.0 context).
                    return {
                        "words": [
                            [{"text": "Bob's", "start": 1.2, "end": 1.8}, {"text": "line!", "start": 1.9, "end": 2.6}],
                            [{"text": "Alice's", "start": 1.1, "end": 1.9}, {"text": "overlap.", "start": 2.0, "end": 2.7}],
                        ]
                    }
                raise AssertionError(f"Unexpected op: {op}")

            # Stem 0 matches Bob, stem 1 matches Alice.
            with patch.object(tools, "run", side_effect=fake_tools_run), \
                 patch.object(diarization, "embed_clips", return_value={"embeddings": [bob_vec, alice_vec]}):
                merged, sep_count, total_wins = diarization.separate_and_transcribe_overlaps(
                    wav,
                    base_words,
                    diar,
                    asr_engine="qwen",
                    language="English",
                    runtime=runtime,
                    free_gpu=lambda: None,
                )

            self.assertEqual(sep_count, 1)
            self.assertEqual(total_wins, 1)
            texts = [(w["speaker"], w["text"]) for w in merged]
            self.assertNotIn(("Alice", "garbled"), texts)
            self.assertIn(("Alice", "Start"), texts)
            self.assertIn(("Alice", "Alice's"), texts)
            self.assertIn(("Alice", "overlap."), texts)
            self.assertIn(("Bob", "Bob's"), texts)
            self.assertIn(("Bob", "line!"), texts)
            self.assertIn(("Bob", "End."), texts)

    def test_dubbing_pipeline_qwen_and_cohere_optional_pyannote_wespeaker(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = _make_runtime(root)
            wav = _tone_wav(root / "scene1.wav", seconds=5.0)
            ref_wav = _tone_wav(root / "alice_ref.wav", seconds=3.0)

            alice_vec = _unit([1.0, 0.0, 0.0, 0.0])
            bob_vec = _unit([0.0, 1.0, 0.0, 0.0])

            with patch.dict("os.environ", {"H3_WORKSPACE_DIR": str(root / "ws")}):
                voice_library.save_speaker("Alice", ref_wav, "Hello I am Alice.", runtime)

                qwen_reply = {
                    "segments": [{"start": 0.1, "end": 4.5, "text": "Hi there. Hey Alice!"}],
                    "language": "English",
                    "groups": [{
                        "start": 0.1,
                        "end": 4.5,
                        "language": "English",
                        "lines": [{"start": 0.1, "end": 4.5, "text": "Hi there. Hey Alice!"}],
                        "words": [
                            {"text": "Hi", "start": 0.2, "end": 0.5},
                            {"text": "there.", "start": 0.6, "end": 1.2},
                            {"text": "Hey", "start": 2.4, "end": 2.8},
                            {"text": "Alice!", "start": 2.9, "end": 3.6},
                        ],
                    }],
                }
                pyannote_reply = {
                    "turns": [
                        {"start": 0.1, "end": 2.0, "speaker": "SPEAKER_00"},
                        {"start": 2.2, "end": 4.2, "speaker": "SPEAKER_01"},
                    ],
                    "exclusive_turns": [
                        {"start": 0.1, "end": 2.0, "speaker": "SPEAKER_00"},
                        {"start": 2.2, "end": 4.2, "speaker": "SPEAKER_01"},
                    ],
                    "overlaps": [],
                    "activity": {"SPEAKER_00": [[0.1, 2.0]], "SPEAKER_01": [[2.2, 4.2]]},
                    "embeddings": {"SPEAKER_00": alice_vec, "SPEAKER_01": bob_vec},
                    "embedding_model": diarization_worker.WESPEAKER_MODEL_ID,
                    "diarization_model": diarization_worker.DIARIZATION_MODEL_ID,
                    "duration": 5.0,
                }

                # 1. Opt-out (diarize_speakers=False): single speaker, no speaker settings unlocked.
                req_plain = pipeline.AnalyzeRequest(
                    str(wav),
                    pipeline=pipeline.PIPELINE_LOCAL,
                    source_language="English",
                    target_language="French",
                    translate=False,
                    separate=False,
                    refine_timestamps=False,
                    diarize_speakers=False,
                )
                # 2. Default (diarize_speakers=True, diarization_backend="nemotron") + WeSpeaker!
                req_diar = pipeline.AnalyzeRequest(
                    str(wav),
                    pipeline=pipeline.PIPELINE_LOCAL,
                    source_language="English",
                    target_language="French",
                    translate=False,
                    separate=False,
                    refine_timestamps=False,
                    match_voices=True,
                    identity_scope="show-a",
                )
                self.assertTrue(req_diar.diarize_speakers)
                self.assertEqual(req_diar.diarization_backend, diarization.BACKEND_NEMOTRON)
                req_pyannote = pipeline.AnalyzeRequest(
                    str(wav),
                    pipeline=pipeline.PIPELINE_LOCAL,
                    source_language="English",
                    target_language="French",
                    translate=False,
                    separate=False,
                    refine_timestamps=False,
                    diarization_backend=diarization.BACKEND_PYANNOTE,
                    match_voices=True,
                    identity_scope="show-a",
                )
                self.assertNotEqual(pipeline._transcript_key(req_plain), pipeline._transcript_key(req_diar))
                self.assertNotEqual(pipeline._transcript_key(req_diar), pipeline._transcript_key(req_pyannote))

                with patch.object(pipeline, "_ffmpeg", side_effect=lambda _args, target, **_kw: _tone_wav(target, 5.0)), \
                     patch.object(pipeline, "probe_audio_seconds", return_value=5.0), \
                     patch.object(tools, "run", return_value=qwen_reply) as mock_tools, \
                     patch.object(diarization, "diarize", return_value=pyannote_reply) as mock_diar, \
                     patch.object(diarization, "embed_clips", return_value={"embeddings": [alice_vec]}):
                    plain_res = list(pipeline.analyze(req_plain, runtime=runtime, free_gpu=lambda: None))[-1]
                    self.assertFalse(voices.speaker_settings_available(plain_res.session))
                    self.assertFalse(voices.overlap_references_available(plain_res.session))
                    self.assertEqual(mock_diar.call_count, 0)

                    diar_res = list(pipeline.analyze(req_diar, runtime=runtime, free_gpu=lambda: None))[-1]
                    self.assertEqual(mock_diar.call_count, 1)
                    self.assertEqual(mock_diar.call_args.kwargs["backend"], diarization.BACKEND_NEMOTRON)
                    # Qwen must have received word_details=True even with refine_timestamps=False!
                    self.assertTrue(mock_tools.call_args.args[1]["word_details"])
                    sess = diar_res.session
                    self.assertEqual([s["speaker"] for s in sess.segments], ["Alice", "speaker1"])
                    self.assertEqual([s["source"] for s in sess.segments], ["Hi there.", "Hey Alice!"])
                    self.assertTrue(voices.speaker_settings_available(sess))
                    self.assertTrue(voices.overlap_references_available(sess))
                    self.assertEqual(
                        voices.default_voice_mode(sess.data["pipeline"], diarized=voices.session_has_diarization(sess)),
                        voices.VOICE_NEAREST,
                    )
                    self.assertIn("Nemotron 3 Diarization detected 2 speaker(s)", diar_res.message)
                    self.assertIn("1 registered character match", diar_res.message)

                # 3. Cohere Transcribe 2.0 + Pyannote + WeSpeaker reuses Alice + persistent speaker1!
                cohere_transcript = {
                    "segments": [{"start": 0.1, "end": 4.5, "speaker": "speaker1", "source": "Hi there. Hey Alice!", "translation": "", "dub": True}],
                    "words": [
                        {"text": "Hi", "start": 0.2, "end": 0.5, "speaker": "speaker1"},
                        {"text": "there.", "start": 0.6, "end": 1.2, "speaker": "speaker1"},
                        {"text": "Hey", "start": 2.4, "end": 2.8, "speaker": "speaker1"},
                        {"text": "Alice!", "start": 2.9, "end": 3.6, "speaker": "speaker1"},
                    ],
                    "groups": [],
                    "speakers": {"speaker1": "Single voice (Cohere Transcribe 2.0)"},
                    "language": "English",
                }
                req_cohere = pipeline.AnalyzeRequest(
                    str(wav),
                    pipeline=pipeline.PIPELINE_COHERE,
                    source_language="English",
                    target_language="French",
                    translate=False,
                    separate=False,
                    refine_timestamps=False,
                    diarize_speakers=True,
                    match_voices=True,
                    identity_scope="show-a",
                )
                with patch.object(pipeline, "_ffmpeg", side_effect=lambda _args, target, **_kw: _tone_wav(target, 5.0)), \
                     patch.object(pipeline, "probe_audio_seconds", return_value=5.0), \
                     patch.object(cohere_transcribe, "transcribe_for_dubbing", return_value=dict(cohere_transcript)), \
                     patch.object(diarization, "diarize", return_value=pyannote_reply), \
                     patch.object(diarization, "embed_clips", return_value={"embeddings": [alice_vec]}):
                    cohere_res = list(pipeline.analyze(req_cohere, runtime=runtime, free_gpu=lambda: None))[-1]
                    self.assertEqual([s["speaker"] for s in cohere_res.session.segments], ["Alice", "speaker1"])
                    self.assertTrue(voices.speaker_settings_available(cohere_res.session))
                    self.assertIn("1 persistent cross-scene match", cohere_res.message)

                # Clearing the identity bank works cleanly.
                self.assertTrue(diarization.clear_identity_bank(runtime, "show-a"))
                self.assertFalse(diarization.clear_identity_bank(runtime, "show-a"))

    def test_audio_studio_transcribe_optional_diarization(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = _make_runtime(root)
            wav = _tone_wav(root / "clip.wav", seconds=4.0)
            qwen_reply = {
                "segments": [{"start": 0.1, "end": 3.5, "text": "Hello. Hi!"}],
                "language": "English",
                "groups": [{
                    "words": [
                        {"text": "Hello.", "start": 0.2, "end": 1.0},
                        {"text": "Hi!", "start": 2.0, "end": 2.8},
                    ]
                }],
            }
            pyannote_reply = {
                "turns": [
                    {"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00"},
                    {"start": 1.8, "end": 3.5, "speaker": "SPEAKER_01"},
                ],
                "exclusive_turns": [
                    {"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00"},
                    {"start": 1.8, "end": 3.5, "speaker": "SPEAKER_01"},
                ],
                "overlaps": [],
                "activity": {},
                "embeddings": {},
                "duration": 4.0,
            }
            with patch.object(audio_transcribe.pcm, "extract_mono_wav", return_value=wav), \
                 patch.object(tools, "run", return_value=qwen_reply), \
                 patch.object(diarization, "diarize", return_value=pyannote_reply):
                result = audio_transcribe.transcribe_audio(
                    wav,
                    runtime,
                    engine=audio_transcribe.ASR_QWEN3,
                    diarize_speakers=True,
                    free_gpu=lambda: None,
                )
            self.assertEqual([s["speaker"] for s in result.segments], ["speaker1", "speaker2"])
            self.assertIn("speaker1: Hello.", result.text)
            self.assertIn("speaker2: Hi!", result.text)
            self.assertEqual(result.diarization["speakers_found"], 2)

    def test_ui_project_keys_and_plan_steps_include_nemotron_pyannote_wespeaker(self):
        for key in (
            "diarize_speakers",
            "diarization_backend",
            "separate_overlaps",
            "match_voices",
            "voice_group",
            "identity_scope",
            "min_speakers",
            "max_speakers",
        ):
            self.assertIn(key, page_payloads.PROJECT_KEYS)

        default_steps = presenters.plan_steps(
            separate=True,
            separator_model="Balanced (BS-Roformer)",
            reuse=True,
            transcription=pipeline.PIPELINE_LOCAL,
            translate=True,
            translator=pipeline.TRANSLATOR_HYMT,
            target_language="Japanese",
        )
        self.assertIn("Nemotron 3 Diarization", default_steps[1][2])

        pyannote_steps = presenters.plan_steps(
            separate=True,
            separator_model="Balanced (BS-Roformer)",
            reuse=True,
            transcription=pipeline.PIPELINE_COHERE,
            translate=True,
            translator=pipeline.TRANSLATOR_HYMT,
            target_language="Japanese",
            diarize_speakers=True,
            diarization_backend="pyannote",
            separate_overlaps=True,
            match_voices=True,
        )
        self.assertIn("Pyannote", pyannote_steps[1][2])
        self.assertIn("SR-CorrNet", pyannote_steps[1][2])
        self.assertIn("WeSpeaker", pyannote_steps[1][2])


if __name__ == "__main__":
    unittest.main()
