"""Azure MAI-Transcribe-2.5 dubbing transcription: credentials, request payload, reply parsing, and pipeline flow."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import requests

from h3_app.dubbing import mai_transcribe, pipeline, session as sessions, voices
from h3_app.errors import H3Error
from h3_ui.dubbing import presenters
from tests.test_dubbing import Workspace, _tone_wav


def _response(status: int, payload=None, *, text: str = "", headers: dict | None = None):
    resp = Mock(spec=requests.Response)
    resp.status_code = status
    resp.headers = headers or {}
    resp.text = text if payload is None else json.dumps(payload)
    if payload is None:
        resp.json.side_effect = ValueError("not json")
    else:
        resp.json.return_value = payload
    return resp


class CredentialsAndDefinitionTests(unittest.TestCase):
    def test_api_key_resolves_explicit_env_lower_and_dotenv(self):
        self.assertEqual(mai_transcribe.api_key("direct-key", env={}), "direct-key")
        self.assertEqual(
            mai_transcribe.api_key(env={"MAISPEECH_API_KEY": "  upper-key  "}),
            "upper-key",
        )
        self.assertEqual(
            mai_transcribe.api_key(env={"maispeech_api_key": "  lower-key  "}),
            "lower-key",
        )
        with TemporaryDirectory() as tmp:
            dotenv = Path(tmp) / ".env"
            dotenv.write_text('maispeech_api_key="dotenv-key"\n', encoding="utf-8")
            self.assertEqual(mai_transcribe.api_key(env={}, dotenv_path=dotenv), "dotenv-key")
            self.assertTrue(mai_transcribe.available(env={}, dotenv_path=dotenv))
        self.assertFalse(mai_transcribe.available(env={}))
        with self.assertRaisesRegex(H3Error, "maispeech_api_key"):
            mai_transcribe.api_key(env={})

    def test_endpoint_defaults_to_eastus_and_normalizes_path(self):
        self.assertEqual(
            mai_transcribe.transcribe_url(env={}),
            "https://eastus.api.cognitive.microsoft.com/speechtotext/transcriptions:transcribe?api-version=2025-10-15",
        )
        self.assertEqual(
            mai_transcribe.transcribe_url(
                "https://westus.api.cognitive.microsoft.com/speechtotext/transcriptions:transcribe?api-version=2024-01-01",
                env={},
            ),
            "https://westus.api.cognitive.microsoft.com/speechtotext/transcriptions:transcribe?api-version=2025-10-15",
        )

    def test_definition_requests_mai_25_diarization_and_word_timestamps(self):
        auto_def = mai_transcribe.build_definition("Auto-detect")
        self.assertEqual(
            auto_def,
            {
                "enhancedMode": {
                    "enabled": True,
                    "model": "MAI-Transcribe-2.5",
                    "modelOptions": {"timestamps": "word"},
                },
                "diarization": {"enabled": True},
            },
        )
        en_def = mai_transcribe.build_definition("English")
        self.assertEqual(en_def["locales"], ["en-US"])
        zh_def = mai_transcribe.build_definition("Chinese")
        self.assertEqual(zh_def["locales"], ["zh-CN"])
        yue_def = mai_transcribe.build_definition("Cantonese")
        self.assertEqual(yue_def["locales"], ["yue-CN"])


class ReplyParsingTests(unittest.TestCase):
    def test_zero_based_speakers_and_word_timestamps_split_into_lines(self):
        reply = {
            "durationMilliseconds": 10660,
            "phrases": [
                {
                    "speaker": 0,
                    "offsetMilliseconds": 100,
                    "durationMilliseconds": 4060,
                    "locale": "en",
                    "text": "Good morning, Sarah. Did you finish?",
                    "words": [
                        {"text": "Good", "offsetMilliseconds": 100, "durationMilliseconds": 200},
                        {"text": "morning,", "offsetMilliseconds": 300, "durationMilliseconds": 380},
                        {"text": "Sarah.", "offsetMilliseconds": 680, "durationMilliseconds": 440},
                        {"text": "Did", "offsetMilliseconds": 2400, "durationMilliseconds": 220},
                        {"text": "you", "offsetMilliseconds": 2620, "durationMilliseconds": 140},
                        {"text": "finish?", "offsetMilliseconds": 2760, "durationMilliseconds": 360},
                    ],
                },
                {
                    "speaker": 1,
                    "offsetMilliseconds": 4980,
                    "durationMilliseconds": 2000,
                    "locale": "en",
                    "text": "Yes, I did.",
                    "words": [
                        {"text": "Yes,", "offsetMilliseconds": 4980, "durationMilliseconds": 400},
                        {"text": "I", "offsetMilliseconds": 5400, "durationMilliseconds": 160},
                        {"text": "did.", "offsetMilliseconds": 5560, "durationMilliseconds": 320},
                    ],
                },
            ],
        }
        parsed = mai_transcribe.parse_reply(reply, duration=10.66)
        self.assertEqual(parsed["language"], "English")
        self.assertEqual(list(parsed["speakers"]), ["speaker1", "speaker2"])
        self.assertEqual(
            [(seg["speaker"], seg["source"], seg["start"], seg["end"]) for seg in parsed["segments"]],
            [
                ("speaker1", "Good morning, Sarah.", 0.1, 1.12),
                ("speaker1", "Did you finish?", 2.4, 3.12),
                ("speaker2", "Yes, I did.", 4.98, 5.88),
            ],
        )
        self.assertEqual(len(parsed["words"]), 9)
        self.assertEqual(parsed["words"][0], {"text": "Good", "start": 0.1, "end": 0.3, "speaker": "speaker1"})
        self.assertEqual(parsed["words"][-1]["speaker"], "speaker2")
        self.assertIn("speaker1", parsed["activity"])
        self.assertIn("speaker2", parsed["activity"])

    def test_chinese_standalone_punctuation_merges_and_matches_native_words(self):
        reply = {
            "durationMilliseconds": 8150,
            "phrases": [
                {
                    "speaker": 0,
                    "offsetMilliseconds": 80,
                    "durationMilliseconds": 4800,
                    "locale": "zh",
                    "text": "你好，欢迎。",
                    "words": [
                        {"text": "你", "offsetMilliseconds": 80, "durationMilliseconds": 200},
                        {"text": "好", "offsetMilliseconds": 280, "durationMilliseconds": 319},
                        {"text": "，", "offsetMilliseconds": 600, "durationMilliseconds": 0},
                        {"text": "欢", "offsetMilliseconds": 960, "durationMilliseconds": 200},
                        {"text": "迎", "offsetMilliseconds": 1160, "durationMilliseconds": 320},
                        {"text": "。", "offsetMilliseconds": 1480, "durationMilliseconds": 0},
                    ],
                }
            ],
        }
        parsed = mai_transcribe.parse_reply(reply, duration=8.15)
        self.assertEqual(parsed["language"], "Chinese")
        self.assertEqual(parsed["segments"][0]["source"], "你好，欢迎。")
        self.assertEqual([w["text"] for w in parsed["words"]], ["你", "好，", "欢", "迎。"])
        fake_session = sessions.Session(Path("."), {"transcript": parsed})
        native = voices._native_words(fake_session, parsed["segments"][0])
        self.assertEqual(len(native), 4)

    def test_phrase_without_words_falls_back_cleanly(self):
        reply = {
            "phrases": [
                {
                    "speaker": 1,
                    "offsetMilliseconds": 500,
                    "durationMilliseconds": 1500,
                    "locale": "ja",
                    "text": "こんにちは。",
                }
            ]
        }
        parsed = mai_transcribe.parse_reply(reply, duration=5.0)
        self.assertEqual(parsed["language"], "Japanese")
        self.assertEqual(parsed["segments"][0]["speaker"], "speaker1")
        self.assertEqual(parsed["segments"][0]["source"], "こんにちは。")

    def test_empty_phrases_raises_error(self):
        with self.assertRaisesRegex(H3Error, "No speech"):
            mai_transcribe.parse_reply({"phrases": []}, duration=5.0)


class RequestExecutionTests(unittest.TestCase):
    def test_transcribe_posts_multipart_with_subscription_key_and_retries_transient(self):
        with TemporaryDirectory() as tmp:
            audio = _tone_wav(Path(tmp) / "clip.wav", 1.0)
            ok_payload = {
                "durationMilliseconds": 1000,
                "phrases": [
                    {
                        "speaker": 0,
                        "offsetMilliseconds": 100,
                        "durationMilliseconds": 600,
                        "locale": "en",
                        "text": "Hello",
                        "words": [{"text": "Hello", "offsetMilliseconds": 100, "durationMilliseconds": 600}],
                    }
                ],
            }
            calls = []

            def fake_post(url, *, headers, files, timeout):
                calls.append((url, headers, json.loads(files["definition"][1]), files["audio"][0], timeout))
                if len(calls) == 1:
                    return _response(429, {"error": {"code": "TooManyRequests", "message": "slow down"}},
                                     headers={"Retry-After": "0.5"})
                return _response(200, ok_payload)

            with patch.object(mai_transcribe.requests, "post", side_effect=fake_post), \
                    patch.object(mai_transcribe.time, "sleep"):
                result = mai_transcribe.transcribe(
                    audio,
                    duration=1.0,
                    source_language="English",
                    env={"maispeech_api_key": "secret-mai-token"},
                )

            self.assertEqual(len(calls), 2)
            url, headers, definition, filename, _timeout = calls[0]
            self.assertEqual(
                url,
                "https://eastus.api.cognitive.microsoft.com/speechtotext/transcriptions:transcribe?api-version=2025-10-15",
            )
            self.assertEqual(headers["Ocp-Apim-Subscription-Key"], "secret-mai-token")
            self.assertEqual(filename, "clip.wav")
            self.assertEqual(definition["enhancedMode"]["model"], "MAI-Transcribe-2.5")
            self.assertEqual(definition["enhancedMode"]["modelOptions"]["timestamps"], "word")
            self.assertEqual(definition["diarization"], {"enabled": True})
            self.assertEqual(definition["locales"], ["en-US"])
            self.assertEqual(result["segments"][0]["source"], "Hello")

    def test_auth_error_fails_without_retrying_or_leaking_key(self):
        with TemporaryDirectory() as tmp:
            audio = _tone_wav(Path(tmp) / "clip.wav", 1.0)
            secret = "super-secret-azure-key"
            with patch.object(
                mai_transcribe.requests,
                "post",
                return_value=_response(401, {"error": {"code": "401", "message": f"Invalid key {secret}"}}),
            ) as post:
                with self.assertRaises(H3Error) as ctx:
                    mai_transcribe.transcribe(audio, duration=1.0, env={"MAISPEECH_API_KEY": secret})
            post.assert_called_once()
            self.assertNotIn(secret, str(ctx.exception))
            self.assertIn("maispeech_api_key", str(ctx.exception))

    def test_duration_limit_rejects_overlong_audio(self):
        with TemporaryDirectory() as tmp:
            audio = _tone_wav(Path(tmp) / "clip.wav", 1.0)
            with self.assertRaisesRegex(H3Error, "2 hours"):
                mai_transcribe.transcribe(audio, duration=3 * 3600, env={"MAISPEECH_API_KEY": "k"})


class PipelineIntegrationTests(Workspace):
    def test_analyze_with_mai_transcribe_25_and_reuse_in_workshop_and_studio(self):
        video = _tone_wav(self.root / "clip.wav", 3.0)
        transcript = {
            "segments": [
                {"start": 0.1, "end": 1.2, "speaker": "speaker1", "source": "Hello there.", "translation": "", "dub": True},
                {"start": 1.5, "end": 2.6, "speaker": "speaker2", "source": "Hi back.", "translation": "", "dub": True},
            ],
            "words": [
                {"text": "Hello", "start": 0.1, "end": 0.6, "speaker": "speaker1"},
                {"text": "there.", "start": 0.6, "end": 1.2, "speaker": "speaker1"},
                {"text": "Hi", "start": 1.5, "end": 2.0, "speaker": "speaker2"},
                {"text": "back.", "start": 2.0, "end": 2.6, "speaker": "speaker2"},
            ],
            "activity": {"speaker1": [[0.1, 1.2]], "speaker2": [[1.5, 2.6]]},
            "speakers": {"speaker1": "", "speaker2": ""},
            "language": "English",
        }
        with patch.dict("os.environ", {"maispeech_api_key": "test-key"}, clear=False), \
                patch.object(pipeline, "_speech_mp3", side_effect=lambda sess, **_: sess.speech_audio), \
                patch.object(pipeline.mai_transcribe, "transcribe", return_value=transcript) as call, \
                patch.object(pipeline.gemini, "translate", return_value=["Bonjour.", "Salut."]):
            # Runs in Workshop (cloud_only=True) without GPU!
            req = pipeline.AnalyzeRequest(
                str(video),
                pipeline=pipeline.PIPELINE_MAI,
                target_language="French",
                translator=pipeline.TRANSLATOR_GEMINI,
                separate=True,
                cloud_only=True,
                api_key="gem-key",
            )
            updates = list(pipeline.analyze(req, runtime=self.runtime, free_gpu=None))
            analysis = updates[-1]
            self.assertIsInstance(analysis, pipeline.Analysis)
            self.assertEqual(call.call_count, 1)
            session = analysis.session
            self.assertEqual(session.data["pipeline"], pipeline.PIPELINE_MAI)
            self.assertEqual(session.data["source_language"], "English")
            self.assertEqual([s["translation"] for s in session.segments], ["Bonjour.", "Salut."])
            self.assertTrue(pipeline.speaker_settings_available(session))
            self.assertTrue(pipeline.overlap_references_available(session))
            self.assertEqual(len(voices._native_words(session, session.segments[0])), 2)

            # Second analysis with identical settings reuses the transcript without calling Azure again.
            updates2 = list(pipeline.analyze(req, runtime=self.runtime, free_gpu=None))
            self.assertIsInstance(updates2[-1], pipeline.Analysis)
            self.assertEqual(call.call_count, 1)
            self.assertIn("Reused the transcript", updates2[-1].message)

    def test_plan_steps_for_mai_transcribe_25_keeps_translate_separate(self):
        steps = presenters.plan_steps(
            separate=True,
            separator_model="Balanced (BS-Roformer)",
            reuse=True,
            transcription=pipeline.PIPELINE_MAI,
            translate=True,
            translator=pipeline.TRANSLATOR_HYMT,
            target_language="Spanish",
            drama3_tags=True,
        )
        self.assertEqual([key for key, _, _ in steps], [presenters.SEPARATION, presenters.TRANSCRIPTION, presenters.TRANSLATION])
        self.assertEqual(steps[1][1], "Transcribe")
        self.assertIn("MAI Transcribe 2.5", steps[1][2])
        self.assertNotIn("Drama 3 audio tags", steps[1][2])


if __name__ == "__main__":
    unittest.main()
