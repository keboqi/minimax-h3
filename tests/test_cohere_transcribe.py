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
    cohere_transcribe_worker as worker_mod,
    pipeline,
    voices,
)
from h3_app.errors import H3Error
from h3_requirements import (
    COHERE_TRANSCRIBE_TRANSFORMERS_REF,
    cohere_transcribe_fingerprint,
    cohere_transcribe_install_commands,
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
        for code, name in worker_mod.LANGUAGES.items():
            self.assertEqual(worker_mod.resolve_language(code), (code, True))
            self.assertEqual(worker_mod.resolve_language(name), (code, True))
        self.assertEqual(worker_mod.resolve_language("en-US"), ("en", True))
        self.assertEqual(worker_mod.resolve_language("zh_CN"), ("zh", True))
        self.assertEqual(worker_mod.resolve_language("Mandarin"), ("zh", True))
        self.assertEqual(worker_mod.resolve_language("jp"), ("ja", True))
        for auto in ("", "Auto", "Auto-detect", "unknown", None):
            self.assertEqual(worker_mod.resolve_language(auto), (None, True))
        for unsupported in ("Russian", "ru", "Hindi", "Thai", "Cantonese"):
            self.assertEqual(worker_mod.resolve_language(unsupported), (None, False))

    def test_transcript_mode_validation(self):
        self.assertEqual(worker_mod.normalize_transcript_mode(None), "verbatim")
        self.assertEqual(worker_mod.normalize_transcript_mode("CLEAN"), "clean")
        with self.assertRaises(ValueError):
            worker_mod.normalize_transcript_mode("fast")

    def test_word_chunks_normalization_and_segment_grouping(self):
        chunks = [
            {"text": "Hello", "timestamp": (0.1, 0.4)},
            {"text": ",", "timestamp": (0.4, 0.45)},
            {"text": "world.", "timestamp": (0.5, 0.9)},
            {"text": "Second", "timestamp": (2.5, 2.9)},
            {"text": "line!", "timestamp": (2.95, 3.4)},
        ]
        words = worker_mod.normalize_word_chunks(chunks, offset=10.0, duration_limit=13.3)
        self.assertEqual(
            words,
            [
                {"text": "Hello,", "start": 10.1, "end": 10.45},
                {"text": "world.", "start": 10.5, "end": 10.9},
                {"text": "Second", "start": 12.5, "end": 12.9},
                {"text": "line!", "start": 12.95, "end": 13.3},
            ],
        )
        segments = worker_mod.words_to_segments(words)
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
        self.assertEqual(worker_mod.words_to_segments(words), [{"start": 0.1, "end": 0.55, "text": "你好。"}])
        self.assertEqual(worker_mod.join_chunk_texts(["你好。", "世界。"], "zh"), "你好。世界。")
        self.assertEqual(worker_mod.join_chunk_texts(["你好。", "世界。"], None), "你好。世界。")
        self.assertEqual(worker_mod.join_chunk_texts(["Hello.", "World."], "en"), "Hello. World.")

    def test_weights_ready_requires_all_checkpoint_files(self):
        with TemporaryDirectory() as tmp:
            models = Path(tmp)
            self.assertFalse(worker_mod.weights_ready(models))
            root = worker_mod.bundle_dir(models)
            for rel in worker_mod.REQUIRED_FILES:
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"ok")
            self.assertTrue(worker_mod.weights_ready(models))

    def test_requirements_fingerprint_and_install_commands(self):
        self.assertEqual(len(cohere_transcribe_fingerprint()), 64)
        cmds = cohere_transcribe_install_commands(Path("/opt/h3/cohere-transcribe-venv"))
        self.assertEqual(cmds[0][:2], ["uv", "venv"])
        self.assertTrue(any(COHERE_TRANSCRIBE_TRANSFORMERS_REF in arg for cmd in cmds for arg in cmd))
        self.assertTrue(any("omnivad==" in arg for cmd in cmds for arg in cmd))
        self.assertTrue(any("onnxruntime" in arg for cmd in cmds for arg in cmd))

    def test_merge_spans_and_language_inference_for_auto_detect(self):
        self.assertEqual(
            worker_mod.merge_spans([(0.1, 1.0), (1.2, 2.0), (2.8, 4.0)], 0.35),
            [(0.1, 2.0), (2.8, 4.0)],
        )
        self.assertEqual(worker_mod.infer_language_from_text("こんにちは世界"), "Japanese")
        self.assertEqual(worker_mod.infer_language_from_text("안녕하세요 반갑습니다"), "Korean")
        self.assertEqual(worker_mod.infer_language_from_text("今天天气很好"), "Chinese")
        self.assertEqual(worker_mod.infer_language_from_text("This is the test and they have been there."), "English")
        self.assertEqual(worker_mod.infer_language_from_text("¿Dónde está todo esto para nosotros?"), "Spanish")
        self.assertEqual(worker_mod.infer_language_from_text("Das ist nicht für sie und wir sind hier."), "German")
        self.assertEqual(worker_mod.infer_language_from_text("12345"), "")

    def test_worker_transcribe_batches_chunks_and_shifts_word_offsets(self):
        class FakeTensor:
            def __init__(self, arr):
                self.arr = np.asarray(arr)

            @property
            def shape(self):
                return self.arr.shape

            def __getitem__(self, item):
                return FakeTensor(self.arr[item])

            def sum(self, axis=-1):
                return FakeTensor(self.arr.sum(axis=axis))

            def float(self):
                return FakeTensor(self.arr.astype(np.float32))

            def __mul__(self, other):
                return FakeTensor(self.arr * other)

            def max(self):
                return FakeTensor(self.arr.max())

            def item(self):
                return self.arr.item()

            def tolist(self):
                return self.arr.tolist()

            def to(self, **_kwargs):
                return self

        class FakeNoGrad:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        class FakeModel:
            device = "cuda:0"
            dtype = "bf16"

            def __init__(self):
                self.batch_sizes = []

            def generate(self, *, input_features, attention_mask, decoder_input_ids, return_alignment_logits=False):
                n = input_features.shape[0]
                self.batch_sizes.append(n)
                seqs = [[i] for i in range(n)]
                if return_alignment_logits:
                    return SimpleNamespace(sequences=seqs, alignment_logits=f"logits-{n}")
                return seqs

        class FakeProcessor:
            def __init__(self):
                self.feature_extractor = SimpleNamespace(hop_length=160, sampling_rate=16000)
                self.chunk_calls = 0

            def apply_transcription_request(self, samples, *, language, transcript_mode):
                self.last_request = (len(samples), language, transcript_mode)
                # 3 chunks: 100 frames (1.0s), 100 frames (1.0s), 50 frames (0.5s) -> 2.5s total
                mask = np.zeros((3, 100), dtype=np.int64)
                mask[0, :100] = 1
                mask[1, :100] = 1
                mask[2, :50] = 1
                return {
                    "input_features": FakeTensor(np.zeros((3, 100, 128), dtype=np.float32)),
                    "attention_mask": FakeTensor(mask),
                    "decoder_input_ids": FakeTensor(np.zeros((3, 6), dtype=np.int64)),
                }

            def decode(self, sequences, skip_special_tokens=True):
                texts = [["First chunk.", "Second chunk."], ["Third."]][self.chunk_calls]
                self.chunk_calls += 1
                return texts[:len(sequences)]

            def align_word_timestamps(self, batch_texts, _logits, _mask, language=None):
                out = []
                for text in batch_texts:
                    parts = text.split()
                    out.append({
                        "text": text,
                        "chunks": [{"text": p, "timestamp": (0.1 + i * 0.3, 0.3 + i * 0.3)} for i, p in enumerate(parts)],
                    })
                return out

        fake_torch = SimpleNamespace(inference_mode=FakeNoGrad)
        with TemporaryDirectory() as tmp:
            wav = _tone_wav(Path(tmp) / "clip.wav", seconds=2.5)
            worker = worker_mod.Worker(Path(tmp))
            fake_model = FakeModel()
            fake_proc = FakeProcessor()
            with patch.dict(sys.modules, {"torch": fake_torch}), \
                 patch.object(worker, "load_model", return_value=(fake_model, fake_proc)), \
                 patch.object(worker, "_load_audio", return_value=np.zeros(int(2.5 * 16000), dtype=np.float32)):
                reply = worker.transcribe({
                    "audio": str(wav),
                    "language": "en",
                    "transcript_mode": "clean",
                    "align_words": True,
                    "use_vad": False,
                    "batch_size": 2,
                })
        self.assertEqual(fake_model.batch_sizes, [2, 1])
        self.assertEqual(fake_proc.last_request[1:], ("en", "clean"))
        self.assertEqual(reply["text"], "First chunk. Second chunk. Third.")
        self.assertEqual(reply["language"], "English")
        self.assertEqual(len(reply["words"]), 5)
        # Chunk 2 starts at 1.0s, chunk 3 starts at 2.0s.
        self.assertEqual(reply["words"][2]["start"], 1.1)
        self.assertEqual(reply["words"][4]["start"], 2.1)
        self.assertEqual([s["text"] for s in reply["segments"]], ["First chunk.", "Second chunk.", "Third."])
        self.assertEqual(len(reply["groups"]), 3)

    def test_worker_transcribe_uses_omnivad_by_default_to_separate_turns(self):
        class FakeTensor:
            def __init__(self, arr):
                self.arr = np.asarray(arr)

            @property
            def shape(self):
                return self.arr.shape

            def __getitem__(self, item):
                return FakeTensor(self.arr[item])

            def sum(self, axis=-1):
                return FakeTensor(self.arr.sum(axis=axis))

            def float(self):
                return FakeTensor(self.arr.astype(np.float32))

            def __mul__(self, other):
                return FakeTensor(self.arr * other)

            def max(self):
                return FakeTensor(self.arr.max())

            def item(self):
                return self.arr.item()

            def tolist(self):
                return self.arr.tolist()

            def to(self, **_kwargs):
                return self

        class FakeNoGrad:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        class FakeModel:
            device = "cuda:0"
            dtype = "bf16"

            def generate(self, *, input_features, attention_mask, decoder_input_ids, return_alignment_logits=False):
                n = input_features.shape[0]
                return SimpleNamespace(sequences=[[i] for i in range(n)], alignment_logits=f"logits-{n}")

        class FakeProcessor:
            def __init__(self):
                self.feature_extractor = SimpleNamespace(hop_length=160, sampling_rate=16000)

            def apply_transcription_request(self, clips, *, language, transcript_mode):
                self.clip_count = len(clips)
                # Two VAD clips: 1.0s (100 frames) and 1.2s (120 frames)
                mask = np.zeros((2, 120), dtype=np.int64)
                mask[0, :100] = 1
                mask[1, :120] = 1
                return {
                    "input_features": FakeTensor(np.zeros((2, 120, 128), dtype=np.float32)),
                    "attention_mask": FakeTensor(mask),
                    "decoder_input_ids": FakeTensor(np.zeros((2, 6), dtype=np.int64)),
                    "audio_chunk_index": [(0, None), (1, None)],
                }

            def decode(self, sequences, skip_special_tokens=True):
                return ["This is speaker one", "And that is speaker two"]

            def align_word_timestamps(self, batch_texts, _logits, _mask, language=None):
                out = []
                for text in batch_texts:
                    parts = text.split()
                    out.append({
                        "text": text,
                        "chunks": [{"text": p, "timestamp": (0.05 + i * 0.18, 0.2 + i * 0.18)} for i, p in enumerate(parts)],
                    })
                return out

        fake_torch = SimpleNamespace(inference_mode=FakeNoGrad)
        with TemporaryDirectory() as tmp:
            wav = _tone_wav(Path(tmp) / "turns.wav", seconds=4.0)
            worker = worker_mod.Worker(Path(tmp))
            fake_proc = FakeProcessor()
            # Two turns separated by 0.5s pause (> 0.35s default merge_gap), no sentence punctuation.
            with patch.dict(sys.modules, {"torch": fake_torch}), \
                 patch.object(worker, "load_model", return_value=(FakeModel(), fake_proc)), \
                 patch.object(worker, "_load_audio", return_value=np.zeros(4 * 16000, dtype=np.float32)), \
                 patch.object(worker, "_speech_spans", return_value=[(0.2, 1.2), (1.7, 2.9)]) as vad_mock:
                reply = worker.transcribe({"audio": str(wav), "language": None})
        vad_mock.assert_called_once()
        self.assertEqual(fake_proc.clip_count, 2)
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

            with patch.object(refinement, "check_runtime", return_value=("node", "npm")), \
                 patch.object(refinement, "_run", side_effect=fake_run), \
                 patch("h3_app.workers.env.setup_lock", side_effect=fake_lock), \
                 patch("h3_app.gpu_runtime.persist_caches"):
                out = refinement.refine(wav, [{"words": [], "language_code": "en"}], root, timeout=30)
            self.assertEqual(out, [{"words": []}])
            self.assertEqual(seen_lock_paths, [root / ".align-runtime.lock"])


if __name__ == "__main__":
    unittest.main()
