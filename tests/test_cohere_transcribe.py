"""Cohere Transcribe 2.0 worker, manager, Audio page, and Dubbing pipeline tests."""

from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

from h3_app.audio import pcm as audio_pcm, transcribe as audio_transcribe
from h3_app.dubbing import (
    cohere_transcribe,
    pipeline,
    voices,
)
from h3_app.errors import H3Error
from h3_requirements import (
    COHERE_TRANSCRIBE_HF_REPO,
    COHERE_TRANSCRIBE_HF_REVISION,
)
from h3_ui.dubbing import page_payloads, presenters


def _tone_wav(path: Path, seconds: float = 2.0, rate: int = 16000) -> Path:
    samples = (np.sin(np.linspace(0, 440 * 2 * np.pi * seconds, int(rate * seconds))) * 8000).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
    return path


class CohereWorkerHelpersTests(unittest.TestCase):
    def test_language_resolution_covers_all_14_and_rejects_unsupported(self):
        for code, name in cohere_transcribe.LANGUAGES.items():
            self.assertEqual(cohere_transcribe.parse_language(code), (code, True))
            self.assertEqual(cohere_transcribe.parse_language(name), (code, True))
        self.assertEqual(cohere_transcribe.parse_language("en-US"), ("en", True))
        self.assertEqual(cohere_transcribe.parse_language("zh_CN"), ("zh", True))
        self.assertEqual(cohere_transcribe.parse_language("Mandarin"), ("zh", True))
        self.assertEqual(cohere_transcribe.parse_language("jp"), ("ja", True))
        for auto in ("", "Auto", "Auto-detect", "unknown", None):
            self.assertEqual(cohere_transcribe.parse_language(auto), (None, True))
        for unsupported in ("Russian", "ru", "Hindi", "Thai", "Cantonese"):
            self.assertEqual(cohere_transcribe.parse_language(unsupported), (None, False))

    def test_transcript_mode_validation(self):
        self.assertEqual(cohere_transcribe.validate_transcript_mode(None), "verbatim")
        self.assertEqual(cohere_transcribe.validate_transcript_mode("CLEAN"), "clean")
        with self.assertRaises(ValueError):
            cohere_transcribe.validate_transcript_mode("fast")

    def test_word_chunks_normalization_and_segment_grouping(self):
        chunks = [
            {"text": "Hello", "timestamp": (0.1, 0.4)},
            {"text": ",", "timestamp": (0.4, 0.45)},
            {"text": "world.", "timestamp": (0.5, 0.9)},
            {"text": "Second", "timestamp": (2.5, 2.9)},
            {"text": "line!", "timestamp": (2.95, 3.4)},
        ]
        words = cohere_transcribe.normalize_word_chunks(chunks, offset=10.0, duration_limit=13.3)
        self.assertEqual(
            words,
            [
                {"text": "Hello,", "start": 10.1, "end": 10.45},
                {"text": "world.", "start": 10.5, "end": 10.9},
                {"text": "Second", "start": 12.5, "end": 12.9},
                {"text": "line!", "start": 12.95, "end": 13.3},
            ],
        )
        segments = cohere_transcribe.words_to_segments(words)
        self.assertEqual(
            segments,
            [
                {"start": 10.1, "end": 10.9, "text": "Hello, world."},
                {"start": 12.5, "end": 13.3, "text": "Second line!"},
            ],
        )

    def test_cjk_words_and_chunks_join_without_spaces(self):
        words = [
            {"text": "你", "start": 0.1, "end": 0.3},
            {"text": "好", "start": 0.3, "end": 0.5},
            {"text": "。", "start": 0.5, "end": 0.55},
        ]
        self.assertEqual(cohere_transcribe.words_to_segments(words), [{"start": 0.1, "end": 0.55, "text": "你好。"}])
        self.assertEqual(cohere_transcribe.join_chunk_texts(["你好。", "世界。"], "zh"), "你好。世界。")
        self.assertEqual(cohere_transcribe.join_chunk_texts(["你好。", "世界。"], None), "你好。世界。")
        self.assertEqual(cohere_transcribe.join_chunk_texts(["Hello.", "World."], "en"), "Hello. World.")

    def test_weights_ready_requires_all_checkpoint_files(self):
        with TemporaryDirectory() as tmp:
            models = Path(tmp)
            self.assertFalse(cohere_transcribe.weights_ready(models))
            root = cohere_transcribe.bundle_dir(models)
            for rel in cohere_transcribe.REQUIRED_FILES:
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"ok")
            self.assertTrue(cohere_transcribe.weights_ready(models))

    def test_requirements_repo_and_revision_pins(self):
        self.assertEqual(COHERE_TRANSCRIBE_HF_REPO, cohere_transcribe.MODEL_ID)
        self.assertEqual(COHERE_TRANSCRIBE_HF_REVISION, cohere_transcribe.MODEL_REVISION)

    def test_merge_spans_and_language_inference_for_auto_detect(self):
        self.assertEqual(
            cohere_transcribe.merge_spans([(0.1, 1.0), (1.2, 2.0), (2.8, 4.0)], 0.35),
            [(0.1, 2.0), (2.8, 4.0)],
        )
        self.assertEqual(cohere_transcribe.infer_language_from_text("こんにちは世界"), "Japanese")
        self.assertEqual(cohere_transcribe.infer_language_from_text("안녕하세요 반갑습니다"), "Korean")
        self.assertEqual(cohere_transcribe.infer_language_from_text("今天天气很好"), "Chinese")
        self.assertEqual(cohere_transcribe.infer_language_from_text("This is the test and they have been there."), "English")
        self.assertEqual(cohere_transcribe.infer_language_from_text("¿Dónde está todo esto para nosotros?"), "Spanish")
        self.assertEqual(cohere_transcribe.infer_language_from_text("Das ist nicht für sie und wir sind hier."), "German")
        self.assertEqual(cohere_transcribe.infer_language_from_text("12345"), "")

    def test_worker_transcribe_batches_chunks_and_shifts_word_offsets(self):
        from unittest.mock import MagicMock

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = _tone_wav(root / "clip.wav", seconds=2.5)
            runtime = SimpleNamespace(
                script_dir=root,
                comfy_dir=root / "ComfyUI",
                output_dir=root / "out",
                generation_timeout=60,
            )
            fake_mgr = MagicMock()
            fake_mgr.settings.endpoint_url = "http://127.0.0.1:8090"
            fake_resp = MagicMock(status_code=200)
            fake_resp.json.return_value = {
                "clips": [
                    {
                        "text": "First chunk. Second chunk. Third.",
                        "language": "en",
                        "chunks": [
                            {
                                "start": 0.0,
                                "end": 1.0,
                                "text": "First chunk.",
                                "words": [
                                    {"text": "First", "start": 0.1, "end": 0.3},
                                    {"text": "chunk.", "start": 0.4, "end": 0.6},
                                ],
                            },
                            {
                                "start": 1.0,
                                "end": 2.0,
                                "text": "Second chunk.",
                                "words": [
                                    {"text": "Second", "start": 1.1, "end": 1.3},
                                    {"text": "chunk.", "start": 1.4, "end": 1.6},
                                ],
                            },
                            {
                                "start": 2.0,
                                "end": 2.5,
                                "text": "Third.",
                                "words": [{"text": "Third.", "start": 2.1, "end": 2.3}],
                            },
                        ],
                    }
                ]
            }
            fake_mgr.post_json.return_value = fake_resp
            with patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr), patch(
                "h3_app.gpu_runtime.persist_caches"
            ):
                reply = cohere_transcribe.transcribe(
                    runtime,
                    wav,
                    language="en",
                    transcript_mode="clean",
                    align_words=True,
                    use_vad=False,
                    free_gpu=lambda: None,
                )
        req_payload = fake_mgr.post_json.call_args.args[1]
        self.assertEqual((req_payload["language"], req_payload["transcript_mode"]), ("en", "clean"))
        self.assertEqual(reply["text"], "First chunk. Second chunk. Third.")
        self.assertEqual(reply["language"], "English")
        self.assertEqual(len(reply["words"]), 5)
        self.assertEqual(reply["words"][2]["start"], 1.1)
        self.assertEqual(reply["words"][4]["start"], 2.1)
        self.assertEqual([s["text"] for s in reply["segments"]], ["First chunk.", "Second chunk.", "Third."])
        self.assertEqual(len(reply["groups"]), 3)

    def test_worker_transcribe_uses_omnivad_by_default_to_separate_turns(self):
        from unittest.mock import MagicMock

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = _tone_wav(root / "turns.wav", seconds=4.0)
            runtime = SimpleNamespace(
                script_dir=root,
                comfy_dir=root / "ComfyUI",
                output_dir=root / "out",
                generation_timeout=60,
            )
            fake_mgr = MagicMock()
            fake_mgr.settings.endpoint_url = "http://127.0.0.1:8090"
            fake_resp = MagicMock(status_code=200)
            fake_resp.json.return_value = {
                "clips": [
                    {
                        "text": "This is speaker one",
                        "words": [
                            {"text": w, "start": round(0.05 + i * 0.18, 3), "end": round(0.2 + i * 0.18, 3)}
                            for i, w in enumerate("This is speaker one".split())
                        ],
                    },
                    {
                        "text": "And that is speaker two",
                        "words": [
                            {"text": w, "start": round(0.05 + i * 0.18, 3), "end": round(0.2 + i * 0.18, 3)}
                            for i, w in enumerate("And that is speaker two".split())
                        ],
                    },
                ]
            }
            fake_mgr.post_json.return_value = fake_resp
            with patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr), patch(
                "h3_app.gpu_runtime.persist_caches"
            ), patch.object(
                cohere_transcribe, "_detect_speech_spans", return_value=[(0.2, 1.2), (1.7, 2.9)]
            ) as vad_mock:
                reply = cohere_transcribe.transcribe(runtime, wav, language=None, free_gpu=lambda: None)
        vad_mock.assert_called_once()
        req_payload = fake_mgr.post_json.call_args.args[1]
        self.assertEqual(len(req_payload["clips"]), 2)
        self.assertEqual(reply["spans"], 2)
        self.assertEqual(reply["language"], "English")
        self.assertEqual([s["text"] for s in reply["segments"]], ["This is speaker one", "And that is speaker two"])
        self.assertEqual(len(reply["groups"]), 2)
        self.assertEqual(reply["groups"][0]["language"], "English")
        self.assertAlmostEqual(reply["groups"][1]["words"][0]["start"], 1.75, places=2)


class CohereIntegrationTests(unittest.TestCase):
    def test_audio_page_transcribe_routes_to_cohere_and_validates_language_before_separation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = SimpleNamespace(output_dir=root)
            source = _tone_wav(root / "source.wav", seconds=1.5)

            def extract(_source, target, **_kwargs):
                target.write_bytes(source.read_bytes())
                return target

            with patch.object(audio_pcm, "extract_mono_wav", side_effect=extract), \
                 patch.object(audio_transcribe.dub_tools, "run") as sep_run:
                with self.assertRaisesRegex(H3Error, "does not support language"):
                    audio_transcribe.transcribe_audio(
                        source,
                        runtime,
                        engine=audio_transcribe.ASR_COHERE,
                        language="Russian",
                        stem_separation="Fast (UVR-MDX-NET)",
                        free_gpu=lambda: None,
                    )
                sep_run.assert_not_called()

            cohere_reply = {
                "text": "Hello world.",
                "language": "English",
                "segments": [{"start": 0.1, "end": 0.9, "text": "Hello world."}],
                "words": [
                    {"text": "Hello", "start": 0.1, "end": 0.45},
                    {"text": "world.", "start": 0.5, "end": 0.9},
                ],
                "groups": [
                    {
                        "start": 0.1,
                        "end": 0.9,
                        "text": "Hello world.",
                        "language": "English",
                        "lines": [{"start": 0.1, "end": 0.9, "text": "Hello world."}],
                        "words": [
                            {"text": "Hello", "start": 0.1, "end": 0.45},
                            {"text": "world.", "start": 0.5, "end": 0.9},
                        ],
                    }
                ],
            }
            refined_words = [
                {"text": "Hello", "start": 0.12, "end": 0.44},
                {"text": "world.", "start": 0.48, "end": 0.88},
            ]
            from h3_app.dubbing import refinement

            with patch.object(audio_pcm, "extract_mono_wav", side_effect=extract), \
                 patch.object(cohere_transcribe, "transcribe", return_value=cohere_reply) as call_cohere, \
                 patch.object(audio_transcribe.dub_tools, "models_dir", return_value=root), \
                 patch.object(refinement, "check_runtime", return_value=("node", "npm")), \
                 patch.object(refinement, "refine", return_value=[{"words": refined_words}]) as call_align:
                res = audio_transcribe.transcribe_audio(
                    source,
                    runtime,
                    engine=audio_transcribe.ASR_COHERE,
                    language="English",
                    align_words=True,
                    transcript_mode="clean",
                    free_gpu=lambda: None,
                )
            self.assertEqual(res.engine, audio_transcribe.ASR_COHERE)
            self.assertEqual(res.text, "Hello world.")
            self.assertEqual(res.language, "English")
            self.assertEqual(call_cohere.call_args.kwargs["language"], "English")
            self.assertEqual(call_cohere.call_args.kwargs["transcript_mode"], "clean")
            self.assertTrue(call_cohere.call_args.kwargs["align_words"])
            self.assertTrue(call_cohere.call_args.kwargs["use_vad"])
            call_align.assert_called_once()
            self.assertEqual(res.words, refined_words)
            self.assertEqual(res.segments[0]["start"], 0.12)
            self.assertEqual(res.segments[0]["end"], 0.88)

            # Graceful fallback when Desert Ant Align is unavailable on host OS.
            with patch.object(audio_pcm, "extract_mono_wav", side_effect=extract), \
                 patch.object(cohere_transcribe, "transcribe", return_value=cohere_reply), \
                 patch.object(refinement, "check_runtime", side_effect=H3Error("Linux only")):
                fallback = audio_transcribe.transcribe_audio(
                    source,
                    runtime,
                    engine=audio_transcribe.ASR_COHERE,
                    language="English",
                    free_gpu=lambda: None,
                )
            self.assertEqual(fallback.segments[0]["start"], 0.1)
            self.assertEqual(fallback.words[0]["start"], 0.1)

    def test_release_for_job_keeps_worker_for_analyze_and_stops_for_others(self):
        with patch.object(cohere_transcribe, "stop") as stop:
            cohere_transcribe.release_for_job(cohere_transcribe.FAMILY)
            cohere_transcribe.release_for_job("dubbing_analyze")
            cohere_transcribe.release_for_job("podcast_align")
            stop.assert_not_called()
            cohere_transcribe.release_for_job("dubbing")
            stop.assert_called_once()

    def test_dubbing_pipeline_analyze_and_reuse_with_cohere(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            comfy = root / "ComfyUI"
            (comfy / "models").mkdir(parents=True)
            out_dir = root / "output"
            out_dir.mkdir()
            runtime = SimpleNamespace(
                script_dir=root,
                comfy_dir=comfy,
                output_dir=out_dir,
                outputs_dir=out_dir,
                generation_timeout=120,
            )
            wav = _tone_wav(root / "clip.wav", seconds=2.0)
            dub_transcript = {
                "segments": [
                    {
                        "start": 0.1,
                        "end": 1.2,
                        "speaker": "speaker1",
                        "source": "Hello there.",
                        "translation": "",
                        "dub": True,
                    }
                ],
                "words": [
                    {"text": "Hello", "start": 0.1, "end": 0.6, "speaker": "speaker1"},
                    {"text": "there.", "start": 0.65, "end": 1.2, "speaker": "speaker1"},
                ],
                "groups": [
                    {
                        "start": 0.1,
                        "end": 1.2,
                        "text": "Hello there.",
                        "language": "English",
                        "lines": [{"start": 0.1, "end": 1.2, "text": "Hello there."}],
                        "words": [
                            {"text": "Hello", "start": 0.1, "end": 0.6},
                            {"text": "there.", "start": 0.65, "end": 1.2},
                        ],
                    }
                ],
                "speakers": {"speaker1": "Single voice (Cohere Transcribe 2.0)"},
                "language": "English",
            }
            refined_words = [
                {"text": "Hello", "start": 0.15, "end": 0.58},
                {"text": "there.", "start": 0.62, "end": 1.15},
            ]
            req = pipeline.AnalyzeRequest(
                str(wav),
                pipeline=pipeline.PIPELINE_COHERE,
                source_language="English",
                target_language="French",
                translator=pipeline.TRANSLATOR_GEMINI,
                separate=False,
                api_key="gem-key",
                cohere_transcript_mode="clean",
                diarize_speakers=False,
            )
            self.assertTrue(req.cohere_vad)
            self.assertTrue(req.refine_timestamps)
            with patch.object(pipeline, "_ffmpeg", side_effect=lambda _args, target, **_kw: _tone_wav(target, 2.0)), \
                 patch.object(pipeline, "probe_audio_seconds", return_value=2.0), \
                 patch.object(cohere_transcribe, "transcribe_for_dubbing",
                              side_effect=lambda *a, **kw: {**dub_transcript, "groups": [dict(g) for g in dub_transcript["groups"]]}) as call, \
                 patch.object(pipeline.refinement, "check_runtime", return_value=("node", "npm")), \
                 patch.object(pipeline.refinement, "refine", return_value=[{"words": refined_words}]) as call_align, \
                 patch.object(pipeline.gemini, "translate", return_value=["Bonjour."]):
                updates = list(pipeline.analyze(req, runtime=runtime, free_gpu=lambda: None))
                analysis = updates[-1]
                self.assertIsInstance(analysis, pipeline.Analysis)
                session = analysis.session
                self.assertEqual(call.call_count, 1)
                self.assertEqual(call.call_args.kwargs["transcript_mode"], "clean")
                self.assertTrue(call.call_args.kwargs["use_vad"])
                self.assertEqual(call.call_args.kwargs["merge_gap"], 0.35)
                call_align.assert_called_once()
                self.assertEqual(session.data["pipeline"], pipeline.PIPELINE_COHERE)
                self.assertEqual(session.data["source_language"], "English")
                self.assertEqual(session.segments[0]["start"], 0.15)
                self.assertEqual(session.segments[0]["end"], 1.15)
                self.assertEqual(session.segments[0]["translation"], "Bonjour.")
                self.assertEqual(len(voices._native_words(session, session.segments[0])), 2)
                self.assertFalse(pipeline.speaker_settings_available(session))

                # Second identical run reuses transcript without calling Cohere again.
                updates2 = list(pipeline.analyze(req, runtime=runtime, free_gpu=lambda: None))
                self.assertEqual(call.call_count, 1)
                self.assertIn("Reused the transcript", updates2[-1].message)

                # Changing transcript_mode or cohere_vad invalidates the transcript cache key.
                req_no_vad = pipeline.AnalyzeRequest(
                    str(wav),
                    pipeline=pipeline.PIPELINE_COHERE,
                    source_language="English",
                    target_language="French",
                    translator=pipeline.TRANSLATOR_GEMINI,
                    separate=False,
                    api_key="gem-key",
                    cohere_transcript_mode="clean",
                    cohere_vad=False,
                    diarize_speakers=False,
                )
                list(pipeline.analyze(req_no_vad, runtime=runtime, free_gpu=lambda: None))
                self.assertEqual(call.call_count, 2)
                self.assertFalse(call.call_args.kwargs["use_vad"])

    def test_dubbing_plan_steps_and_catalog_include_cohere(self):
        self.assertIn(pipeline.PIPELINE_COHERE, pipeline.PIPELINES)
        self.assertNotIn(pipeline.PIPELINE_COHERE, pipeline.CLOUD_PIPELINES)
        self.assertIn(pipeline.PIPELINE_COHERE, [key for key, _, _ in page_payloads.TRANSCRIPTIONS])
        self.assertIn("cohere_transcript_mode", page_payloads.PROJECT_KEYS)
        self.assertIn("cohere_vad", page_payloads.PROJECT_KEYS)
        steps = presenters.plan_steps(
            separate=True,
            separator_model="Balanced (BS-Roformer)",
            reuse=True,
            transcription=pipeline.PIPELINE_COHERE,
            translate=True,
            translator=pipeline.TRANSLATOR_HYMT,
            target_language="Japanese",
        )
        self.assertEqual(steps[1][1], "Transcribe")
        self.assertIn("Cohere Transcribe 2.0", steps[1][2])
        self.assertIn("OmniVAD", steps[1][2])

    def test_refinement_first_install_passes_lock_path_to_setup_lock(self):
        import json
        from h3_app.dubbing import refinement

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = _tone_wav(root / "clip.wav", seconds=1.0)
            seen_lock_paths = []

            def fake_run(cmd, *, timeout):
                if cmd[1:] == ["--version"]:
                    return SimpleNamespace(stdout="v22.14.0\n")
                if cmd[0] == "npm":
                    pkg = root / "align-runtime" / "node_modules" / "@desert-ant-labs" / "align" / "package.json"
                    pkg.parent.mkdir(parents=True, exist_ok=True)
                    pkg.write_text(json.dumps({"version": refinement.SDK_VERSION}), encoding="utf-8")
                    return SimpleNamespace(stdout="")
                if cmd[0] == "node":
                    job = json.loads(Path(cmd[2]).read_text(encoding="utf-8"))
                    Path(job["output"]).write_text(json.dumps([{"words": []}]), encoding="utf-8")
                    return SimpleNamespace(stdout="")
                return SimpleNamespace(stdout="")

            from contextlib import contextmanager

            @contextmanager
            def fake_lock(path):
                seen_lock_paths.append(Path(path))
                yield

            fake_worker = SimpleNamespace(
                alive=lambda: True,
                key=None,
                wait_ready=lambda **_kw: None,
                request=lambda *_a, **_kw: [{"words": []}],
                close=lambda: None,
            )

            with patch.object(refinement, "check_runtime", return_value=("node", "npm")), \
                 patch.object(refinement, "_run", side_effect=fake_run), \
                 patch.object(refinement, "_ResidentAlignWorker", return_value=fake_worker), \
                 patch("h3_app.workers.env.setup_lock", side_effect=fake_lock), \
                 patch("h3_app.gpu_runtime.persist_caches"):
                out = refinement.refine(wav, [{"words": [], "language_code": "en"}], root, timeout=30)
            self.assertEqual(out, [{"words": []}])
            self.assertEqual(seen_lock_paths, [root / ".align-runtime.lock"])


if __name__ == "__main__":
    unittest.main()
