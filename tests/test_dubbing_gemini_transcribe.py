"""Gemini Transcribe 1 (Free/Paid tiers, keys, durations) and Audio -> Transcript cloud ASR tests."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import requests

from h3_app.audio import transcribe as audio_transcribe
from h3_app.dubbing import gemini_transcribe, mai_transcribe, pipeline, voices
from h3_app.errors import H3Error
from h3_app.llm import gemini as llm_gemini
from h3_ui.dubbing import presenters
from tests.test_dubbing import Workspace, _tone_wav


def _response(status: int, payload=None, *, text: str = "", headers: dict | None = None):
    resp = Mock(spec=requests.Response)
    resp.status_code = status
    resp.ok = 200 <= status < 300
    resp.headers = headers or {}
    resp.text = text if payload is None else json.dumps(payload)
    if payload is None:
        resp.json.side_effect = ValueError("not json")
    else:
        resp.json.return_value = payload
    return resp


class CredentialsAndTierTests(unittest.TestCase):
    def test_free_and_paid_keys_are_strictly_separate(self):
        env_both = {"GEMINI_FREE_API_KEY": "free-key", "GEMINI_API_KEY": "paid-key"}
        self.assertEqual(gemini_transcribe.api_key("free", env=env_both), "free-key")
        self.assertEqual(gemini_transcribe.api_key("paid", env=env_both), "paid-key")

        # Free tier must not fall back to GEMINI_API_KEY (avoids accidental billing).
        self.assertFalse(gemini_transcribe.available("free", env={"GEMINI_API_KEY": "paid-only"}))
        with self.assertRaisesRegex(H3Error, "GEMINI_FREE_API_KEY"):
            gemini_transcribe.api_key("free", env={"GEMINI_API_KEY": "paid-only"})

        # Paid tier must not fall back to GEMINI_FREE_API_KEY.
        self.assertFalse(gemini_transcribe.available("paid", env={"GEMINI_FREE_API_KEY": "free-only"}))
        with self.assertRaisesRegex(H3Error, "GEMINI_API_KEY"):
            gemini_transcribe.api_key("paid", env={"GEMINI_FREE_API_KEY": "free-only"})

        # Explicit override wins for either tier.
        self.assertEqual(gemini_transcribe.api_key("free", "override-k", env={}), "override-k")
        self.assertEqual(gemini_transcribe.api_key("paid", "override-k", env={}), "override-k")

        # Lowercase env + .env fallback work.
        self.assertEqual(
            gemini_transcribe.api_key("free", env={"gemini_free_api_key": "lower-free"}),
            "lower-free",
        )
        with TemporaryDirectory() as tmp:
            dotenv = Path(tmp) / ".env"
            dotenv.write_text('GEMINI_FREE_API_KEY="dotenv-free"\nGEMINI_API_KEY="dotenv-paid"\n', encoding="utf-8")
            self.assertEqual(gemini_transcribe.api_key("free", env={}, dotenv_path=dotenv), "dotenv-free")
            self.assertEqual(gemini_transcribe.api_key("paid", env={}, dotenv_path=dotenv), "dotenv-paid")

    def test_tier_status_and_duration_limits_differ_by_tier(self):
        self.assertEqual(gemini_transcribe.max_seconds("free"), 3600)
        self.assertEqual(gemini_transcribe.max_seconds("paid"), 8 * 3600)
        self.assertEqual(gemini_transcribe.duration_label("free"), "1 hour")
        self.assertEqual(gemini_transcribe.duration_label("paid"), "8 hours")

        status_paid_only = gemini_transcribe.tier_status(env={"GEMINI_API_KEY": "paid-k"})
        self.assertFalse(status_paid_only["free_configured"])
        self.assertTrue(status_paid_only["paid_configured"])
        self.assertEqual(status_paid_only["default_tier"], "paid")

        status_free_only = gemini_transcribe.tier_status(env={"GEMINI_FREE_API_KEY": "free-k"})
        self.assertTrue(status_free_only["free_configured"])
        self.assertFalse(status_free_only["paid_configured"])
        self.assertEqual(status_free_only["default_tier"], "free")

    def test_duration_limit_rejects_overlong_audio_per_tier(self):
        with TemporaryDirectory() as tmp:
            audio = _tone_wav(Path(tmp) / "clip.wav", 1.0)
            # 90 minutes exceeds Free (1 hour) -> suggests Paid tier.
            with self.assertRaisesRegex(H3Error, "1 hour.*Paid"):
                gemini_transcribe.transcribe(
                    audio,
                    tier="free",
                    duration=90 * 60,
                    env={"GEMINI_FREE_API_KEY": "free-k"},
                )
            # 9 hours exceeds Paid (8 hours).
            with self.assertRaisesRegex(H3Error, "8 hours"):
                gemini_transcribe.transcribe(
                    audio,
                    tier="paid",
                    duration=9 * 3600,
                    env={"GEMINI_API_KEY": "paid-k"},
                )


class RequestAndReplyParsingTests(unittest.TestCase):
    def test_build_request_verbatim_diarization_word_timestamps_and_locale(self):
        req = gemini_transcribe.build_request(
            "https://generativelanguage.googleapis.com/v1beta/files/abc",
            "audio/mpeg",
            source_language="Chinese",
            diarize=True,
            word_timestamps=True,
        )
        self.assertEqual(req["model"], "gemini-transcribe-1")
        self.assertEqual(req["input"][0]["type"], "audio")
        self.assertEqual(req["input"][0]["uri"], "https://generativelanguage.googleapis.com/v1beta/files/abc")
        tc = req["generation_config"]["transcription_config"]
        self.assertEqual(tc["language_codes"], ["zh-CN"])
        self.assertEqual(
            tc["mode"],
            {"type": "verbatim", "diarization_mode": "speaker", "timestamp_granularities": ["word"]},
        )

        auto_req = gemini_transcribe.build_request(
            "https://generativelanguage.googleapis.com/v1beta/files/abc",
            "audio/wav",
            source_language="Auto-detect",
            diarize=False,
            word_timestamps=False,
        )
        self.assertNotIn("language_codes", auto_req["generation_config"]["transcription_config"])
        self.assertEqual(auto_req["generation_config"]["transcription_config"]["mode"], {"type": "verbatim"})

    def test_parse_reply_handles_steps_and_outputs_word_info_and_zero_based_speakers(self):
        reply = {
            "steps": [
                {
                    "content": [
                        {
                            "type": "text",
                            "text": "Hello world. How are you?",
                            "annotations": [
                                {"type": "word_info", "text": "Hello", "start_offset": "0.10s", "end_offset": "0.45s", "speaker": "spk_0", "language_code": "en-US"},
                                {"type": "word_info", "text": "world", "start_offset": "0.50s", "end_offset": "0.95s", "speaker": "spk_0", "language_code": "en-US"},
                                {"type": "word_info", "text": ".", "start_offset": "0.95s", "end_offset": "0.95s", "speaker": "spk_0"},
                                {"type": "word_info", "text": "How", "start_offset": "1.60s", "end_offset": "1.85s", "speaker": "spk_1", "language_code": "en-US"},
                                {"type": "word_info", "text": "are", "start_offset": "1.90s", "end_offset": "2.10s", "speaker": "spk_1"},
                                {"type": "word_info", "text": "you?", "start_offset": "2.15s", "end_offset": "2.50s", "speaker": "spk_1"},
                            ],
                        }
                    ]
                }
            ]
        }
        parsed = gemini_transcribe.parse_reply(reply, duration=3.0)
        self.assertEqual(parsed["language"], "English")
        self.assertEqual(list(parsed["speakers"].keys()), ["speaker1", "speaker2"])
        self.assertEqual(len(parsed["segments"]), 2)
        self.assertEqual(parsed["segments"][0]["speaker"], "speaker1")
        self.assertEqual(parsed["segments"][0]["source"], "Hello world.")
        self.assertEqual(parsed["segments"][1]["speaker"], "speaker2")
        self.assertEqual(parsed["segments"][1]["source"], "How are you?")
        self.assertEqual(len(parsed["words"]), 5)

    def test_parse_reply_falls_back_to_plain_output_text(self):
        reply = {"outputs": [{"type": "text", "text": "Plain transcript without word timestamps."}]}
        parsed = gemini_transcribe.parse_reply(reply, duration=4.5)
        self.assertEqual(len(parsed["segments"]), 1)
        self.assertEqual(parsed["segments"][0]["source"], "Plain transcript without word timestamps.")
        self.assertEqual(parsed["segments"][0]["end"], 4.5)
        self.assertEqual(parsed["words"], [])

    def test_transcribe_retries_without_diarization_over_15_minutes(self):
        with TemporaryDirectory() as tmp:
            audio = _tone_wav(Path(tmp) / "long.wav", 1.0)
            ok_payload = {
                "outputs": [
                    {
                        "type": "text",
                        "text": "Long speech.",
                        "annotations": [
                            {"type": "word_info", "text": "Long", "start_offset": "1.0s", "end_offset": "1.5s"},
                            {"type": "word_info", "text": "speech.", "start_offset": "1.6s", "end_offset": "2.2s"},
                        ],
                    }
                ]
            }
            fake_session = Mock()
            fake_session.__enter__ = Mock(return_value=fake_session)
            fake_session.__exit__ = Mock(return_value=None)
            fake_session.upload.return_value = {"name": "files/1", "uri": "https://files/1", "mimeType": "audio/wav", "state": "ACTIVE"}
            fake_session.wait_until_active.side_effect = lambda info: info
            fake_session.http.post.side_effect = [
                _response(400, {"error": {"message": "Diarization limited to 15 minutes"}}),
                _response(200, ok_payload),
            ]
            with patch.object(llm_gemini, "Session", return_value=fake_session):
                parsed = gemini_transcribe.transcribe(
                    audio,
                    tier="paid",
                    duration=20 * 60,
                    diarize=True,
                    env={"GEMINI_API_KEY": "paid-k"},
                )
            self.assertEqual(fake_session.http.post.call_count, 2)
            first_mode = fake_session.http.post.call_args_list[0].kwargs["json"]["generation_config"]["transcription_config"]["mode"]
            second_mode = fake_session.http.post.call_args_list[1].kwargs["json"]["generation_config"]["transcription_config"]["mode"]
            self.assertEqual(first_mode.get("diarization_mode"), "speaker")
            self.assertNotIn("diarization_mode", second_mode)
            self.assertEqual(parsed["segments"][0]["source"], "Long speech.")


class DubbingAndAudioTranscriptIntegrationTests(Workspace):
    def test_dubbing_analyze_with_gemini_transcribe_1_and_reuse(self):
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
        with patch.dict("os.environ", {"GEMINI_FREE_API_KEY": "free-test-key"}, clear=False), \
                patch.object(pipeline, "_speech_mp3", side_effect=lambda sess, **_: sess.speech_audio), \
                patch.object(pipeline.gemini_transcribe, "transcribe", return_value=transcript) as call, \
                patch.object(pipeline.gemini, "translate", return_value=["Bonjour.", "Salut."]):
            req = pipeline.AnalyzeRequest(
                str(video),
                pipeline=pipeline.PIPELINE_GEMINI_TRANSCRIBE,
                target_language="French",
                translator=pipeline.TRANSLATOR_GEMINI,
                separate=True,
                cloud_only=True,
                gemini_transcribe_tier="free",
            )
            updates = list(pipeline.analyze(req, runtime=self.runtime, free_gpu=None))
            analysis = updates[-1]
            self.assertIsInstance(analysis, pipeline.Analysis)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(call.call_args.kwargs["tier"], "free")
            session = analysis.session
            self.assertEqual(session.data["pipeline"], pipeline.PIPELINE_GEMINI_TRANSCRIBE)
            self.assertEqual([s["translation"] for s in session.segments], ["Bonjour.", "Salut."])
            self.assertTrue(pipeline.speaker_settings_available(session))
            self.assertTrue(pipeline.overlap_references_available(session))
            self.assertEqual(len(voices._native_words(session, session.segments[0])), 2)

            # Reuse works on second run.
            updates2 = list(pipeline.analyze(req, runtime=self.runtime, free_gpu=None))
            self.assertEqual(call.call_count, 1)
            self.assertIn("Reused the transcript", updates2[-1].message)

    def test_plan_steps_for_gemini_transcribe_1(self):
        steps = presenters.plan_steps(
            separate=True,
            separator_model="Balanced (BS-Roformer)",
            reuse=True,
            transcription=pipeline.PIPELINE_GEMINI_TRANSCRIBE,
            translate=True,
            translator=pipeline.TRANSLATOR_HYMT,
            target_language="Spanish",
        )
        self.assertEqual([k for k, _, _ in steps], [presenters.SEPARATION, presenters.TRANSCRIPTION, presenters.TRANSLATION])
        self.assertIn("Gemini Transcribe 1", steps[1][2])

    def test_audio_transcribe_supports_cloud_mai_and_gemini_transcribe_1(self):
        clip = _tone_wav(self.root / "voice.wav", 2.5)
        reply = {
            "segments": [
                {"start": 0.1, "end": 1.1, "speaker": "speaker1", "source": "Good morning.", "translation": "", "dub": True},
                {"start": 1.3, "end": 2.2, "speaker": "speaker2", "source": "Good evening.", "translation": "", "dub": True},
            ],
            "words": [
                {"text": "Good", "start": 0.1, "end": 0.5, "speaker": "speaker1"},
                {"text": "morning.", "start": 0.5, "end": 1.1, "speaker": "speaker1"},
                {"text": "Good", "start": 1.3, "end": 1.7, "speaker": "speaker2"},
                {"text": "evening.", "start": 1.7, "end": 2.2, "speaker": "speaker2"},
            ],
            "activity": {"speaker1": [[0.1, 1.1]], "speaker2": [[1.3, 2.2]]},
            "speakers": {"speaker1": "", "speaker2": ""},
            "language": "English",
        }
        with patch.dict("os.environ", {"MAISPEECH_API_KEY": "mai-k", "GEMINI_API_KEY": "paid-k"}, clear=False), \
                patch.object(audio_transcribe, "_encode_cloud_mp3", side_effect=lambda wav, _mp3: wav), \
                patch.object(mai_transcribe, "transcribe", return_value=reply) as mai_call, \
                patch.object(gemini_transcribe, "transcribe", return_value=reply) as gem_call:
            mai_res = audio_transcribe.transcribe_audio(
                clip,
                self.runtime,
                engine=audio_transcribe.ASR_MAI,
                language="English",
                align_words=True,
                free_gpu=lambda: None,
            )
            self.assertEqual(mai_call.call_count, 1)
            self.assertEqual(mai_res.engine, audio_transcribe.ASR_MAI)
            self.assertEqual(mai_res.language, "English")
            self.assertIn("speaker1: Good morning.", mai_res.text)
            self.assertEqual(len(mai_res.segments[0]["words"]), 2)

            gem_res = audio_transcribe.transcribe_audio(
                clip,
                self.runtime,
                engine=audio_transcribe.ASR_GEMINI_TRANSCRIBE,
                language="English",
                align_words=True,
                gemini_transcribe_tier="paid",
                free_gpu=lambda: None,
            )
            self.assertEqual(gem_call.call_count, 1)
            self.assertEqual(gem_call.call_args.kwargs["tier"], "paid")
            self.assertEqual(gem_res.engine, audio_transcribe.ASR_GEMINI_TRANSCRIBE)
            self.assertIn("speaker2: Good evening.", gem_res.text)
            self.assertEqual(len(gem_res.segments[1]["words"]), 2)

    def test_audio_boot_exposes_cloud_asr_engines_and_status(self):
        from h3_ui.audio.page import AudioPageServices, AudioPageState

        state = AudioPageState(
            AudioPageServices(
                root=lambda: self.root / "audio_state",
                runtime=lambda: self.runtime,
                free_gpu=lambda: None,
            )
        )
        with patch.dict("os.environ", {"MAISPEECH_API_KEY": "mai-k", "GEMINI_FREE_API_KEY": "free-k"}, clear=False):
            payload = state.boot_payload("owner-1")
        engine_ids = [item["id"] for item in payload["asr_engines"]]
        self.assertIn(audio_transcribe.ASR_MAI, engine_ids)
        self.assertIn(audio_transcribe.ASR_GEMINI_TRANSCRIBE, engine_ids)
        self.assertTrue(payload["mai_configured"])
        self.assertTrue(payload["gemini_transcribe"]["free_configured"])
        self.assertEqual(payload["gemini_transcribe"]["tiers"][0]["max_seconds"], 3600)
        self.assertEqual(payload["gemini_transcribe"]["tiers"][1]["max_seconds"], 8 * 3600)


if __name__ == "__main__":
    unittest.main()
