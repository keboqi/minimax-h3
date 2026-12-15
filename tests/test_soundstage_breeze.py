"""Tests for Breeze-TTS-2 in Soundstage: Voice Design, auto-translation (single & line-by-line), and Speak."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np

from h3_app.audio import breeze_script, pcm as audio_pcm
from h3_app.audio.serving import BACKEND_VLLM_OMNI, BreezeServingSettings, OmniBreezeServer
from h3_app.config import RuntimeConfig
from h3_app.drama3 import voice_design as drama3_vd
from h3_app.soundstage.results import SOUNDSTAGE_FAMILY, result_settings
from h3_app.drama3.serving import audio as drama_audio, generate as drama_generate
from h3_app.generation import requests as generation_requests
from h3_app.generation.drama3 import validate_drama3
from h3_app.generation.results import GenerationUpdate
from h3_app.jobs import JOBS
from h3_app.llm import gemma
from h3_app.provenance import write_snapshot
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.soundstage.controls import UPLOAD_VOICE
from h3_ui.soundstage.handlers import SoundstageHandlers, SoundstageServices
from h3_ui.soundstage.page import install_soundstage_page, result_payload

API = "/soundstage/api"


class _FakeHttpResponse:
    def __init__(self, status: int, payload: dict | None = None):
        self.status_code = status
        self.ok = 200 <= status < 300
        self._payload = payload or {}

    def json(self):
        return self._payload


def _gemma_reply(text: str, tokens: int = 120) -> _FakeHttpResponse:
    return _FakeHttpResponse(
        200,
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "internal thought", "thought": True},
                            {"text": text},
                        ]
                    }
                }
            ],
            "usageMetadata": {"totalTokenCount": tokens},
        },
    )


def _runtime(root: Path) -> RuntimeConfig:
    return RuntimeConfig.from_environment(
        Path(__file__).resolve().parents[1],
        {
            "COMFY_DIR": str(root / "comfy"),
            "GRADIO_OUTPUT_DIR": str(root / "gradio_out"),
        },
    )


class GemmaExplicitModelTests(unittest.TestCase):
    def setUp(self):
        env_patch = patch.dict(os.environ, {"H3_GEMMA": "1", "GEMINI_API_KEY": "test-key"})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        budget_patch = patch.object(gemma, "_BUDGET", gemma._Budget())
        budget_patch.start()
        self.addCleanup(budget_patch.stop)

    def test_explicit_model_targets_requested_gemma_first_and_falls_back_on_429(self):
        with patch("requests.post", side_effect=[_FakeHttpResponse(429), _gemma_reply('{"ok": true}')]) as post:
            ans = gemma.ask_json(
                "translate",
                model="gemma-4-26b-a4b-it",
                max_output_tokens=4096,
                temperature=0.3,
                bypass_budget=True,
            )
        self.assertEqual(ans, {"ok": True})
        urls = [call.args[0] for call in post.call_args_list]
        self.assertIn("gemma-4-26b-a4b-it", urls[0])
        self.assertIn("gemma-4-31b-it", urls[1])
        self.assertEqual(post.call_args_list[0].kwargs["json"]["generationConfig"]["temperature"], 0.3)


class BreezeAutoTranslateModesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.runtime = _runtime(self.root)

    def test_single_request_mode_uses_gemma_26b_and_translates_all_lines_in_one_call(self):
        items = [
            {"id": "0", "speaker": "Mia", "text": "[hushed, uneasy] They cut channel four, [sighs] do not answer.", "cast_hint": "Warm contralto"},
            {"id": "1", "speaker": "Leo", "text": "Wait—who is out there?", "cast_hint": "Sharp tenor"},
        ]
        reply = {
            "items": [
                {
                    "id": "0",
                    "language": "en",
                    "instructions": "Speak in a hushed, tense warning with restrained urgency.",
                    "text": "They cut channel four, (sighs) do not answer.",
                },
                {
                    "id": "1",
                    "language": "en",
                    "instructions": "Ask quickly with guarded alertness and rising tension.",
                    "text": "Wait—who is out there?",
                },
            ]
        }
        seen_progress: list[str] = []
        with patch("h3_app.audio.breeze_script.gemma.ask_json", return_value=reply) as mocked:
            adapted = breeze_script.adapt_drama3_lines_for_breeze(
                items,
                runtime=self.runtime,
                mode=breeze_script.TRANSLATE_MODE_SINGLE,
                model=breeze_script.GEMMA_SINGLE_DEFAULT_MODEL,
                progress=seen_progress.append,
                translate_all_lines=True,
            )
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(mocked.call_args.kwargs["model"], "gemma-4-26b-a4b-it")
        self.assertTrue(mocked.call_args.kwargs["bypass_budget"])
        self.assertEqual([r.source_mode for r in adapted], ["gemma", "gemma"])
        self.assertIn("(sighs)", adapted[0].text)
        self.assertIn("Warm contralto", mocked.call_args.args[0])
        self.assertTrue(any("gemma-4-26b-a4b-it" in msg for msg in seen_progress))

        # Second call with same mode+model hits cache
        with patch("h3_app.audio.breeze_script.gemma.ask_json") as mocked2:
            cached = breeze_script.adapt_drama3_lines_for_breeze(
                items,
                runtime=self.runtime,
                mode=breeze_script.TRANSLATE_MODE_SINGLE,
                model=breeze_script.GEMMA_SINGLE_DEFAULT_MODEL,
                translate_all_lines=True,
            )
        mocked2.assert_not_called()
        self.assertEqual([r.source_mode for r in cached], ["cache", "cache"])

    def test_line_by_line_mode_uses_gemma_31b_with_neighbor_context_and_separate_cache(self):
        items = [
            {"id": "0", "speaker": "Mia", "text": "[softly] 别回头。"},
            {"id": "1", "speaker": "Leo", "text": "[sighs] 已经太晚了。"},
        ]
        replies = [
            {"items": [{"id": "0", "language": "zh", "instructions": "压低声音轻声提醒，带着克制的不安。", "text": "别回头。"}]},
            {"items": [{"id": "1", "language": "zh", "instructions": "沉重地轻叹后缓缓说出，带着无奈。", "text": "[叹气] 已经太晚了。"}]},
        ]
        seen_progress: list[str] = []
        with patch("h3_app.audio.breeze_script.gemma.ask_json", side_effect=replies) as mocked:
            adapted = breeze_script.adapt_drama3_lines_for_breeze(
                items,
                runtime=self.runtime,
                mode=breeze_script.TRANSLATE_MODE_LINE_BY_LINE,
                model=breeze_script.GEMMA_LINE_BY_LINE_DEFAULT_MODEL,
                progress=seen_progress.append,
                translate_all_lines=True,
            )
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(mocked.call_args_list[0].kwargs["model"], "gemma-4-31b-it")
        self.assertEqual(mocked.call_args_list[1].kwargs["model"], "gemma-4-31b-it")
        # Neighbor context is included in line-by-line prompts
        self.assertIn("next_line", mocked.call_args_list[0].args[0])
        self.assertIn("prev_line", mocked.call_args_list[1].args[0])
        self.assertEqual(adapted[0].language, "zh")
        self.assertEqual(adapted[1].text, "[叹气] 已经太晚了。")
        self.assertEqual(len(seen_progress), 2)
        self.assertIn("1/2", seen_progress[0])
        self.assertIn("2/2", seen_progress[1])

    def test_selected_gemini_and_openai_models_route_to_write_prompt(self):
        items = [{"id": "0", "speaker": "Mia", "text": "[warmly] Good morning."}]
        reply_json = json.dumps({
            "items": [{"id": "0", "language": "en", "instructions": "Greet warmly with bright energy.", "text": "Good morning."}]
        })
        with patch("h3_app.audio.breeze_script.common.write_prompt", return_value=(reply_json, "Enhanced")) as mocked:
            out = breeze_script.adapt_drama3_lines_for_breeze(
                items,
                runtime=self.runtime,
                writer_config={"prompt_writer_backend": "OpenAI-compatible", "openai_model": "gpt-6-luna"},
                mode="single",
                model=breeze_script.BREEZE_TRANSLATE_OPENAI_MODEL,
                translate_all_lines=True,
            )
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(mocked.call_args.kwargs["backend"], "OpenAI-compatible")
        self.assertEqual(mocked.call_args.kwargs["openai_model"], "gpt-6-luna")
        self.assertEqual(out[0].source_mode, "llm")

    def test_skip_mode_strips_drama3_tags_without_llm_calls(self):
        items = [
            {
                "id": "0",
                "speaker": "Mia",
                "text": "<phone_call>[hushed, uneasy] <whisper>Stay quiet</whisper> <#0.5#> [sighs] (laughs) here{hɪr}.</phone_call>",
                "cast_hint": "Warm contralto",
            },
            {
                "id": "1",
                "speaker": "林",
                "text": "[紧张地] <soft>别出声</soft> [sighs] [叹气] 很重{zhòng}。",
                "cast_hint": "低沉男声",
            },
        ]
        with patch("h3_app.audio.breeze_script.gemma.ask_json") as mocked_gemma, \
                patch("h3_app.audio.breeze_script.common.write_prompt") as mocked_writer:
            out = breeze_script.adapt_drama3_lines_for_breeze(
                items,
                runtime=self.runtime,
                mode=breeze_script.TRANSLATE_MODE_SKIP,
                translate_all_lines=True,
            )
        mocked_gemma.assert_not_called()
        mocked_writer.assert_not_called()
        self.assertEqual([row.source_mode for row in out], ["skip", "skip"])
        self.assertEqual(out[0].instructions, "")
        self.assertEqual(out[0].text, "Stay quiet (laughs) here.")
        self.assertEqual(out[1].instructions, "")
        self.assertEqual(out[1].text, "别出声 [叹气] 很重。")


class SoundstageBreezeVoiceDesignTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.runtime = _runtime(self.root)
        self.runtime.output_dir.mkdir(parents=True, exist_ok=True)
        self.handlers = SoundstageHandlers(
            SoundstageServices(
                runtime_config=lambda: self.runtime,
                stage_file=lambda path, *_a, **_kw: str(path),
                generation_services=lambda: SimpleNamespace(models=Mock()),
                free_gpu=lambda: None,
            )
        )

    def test_voice_design_engines_include_breeze(self):
        self.assertIn(drama3_vd.ENGINE_BREEZE, drama3_vd.VOICE_DESIGN_ENGINES)

    def test_single_and_batch_breeze_voice_design_clamps_drama3_expressive_temperature(self):
        samples = np.full(12000, 0.15, dtype=np.float32)
        wav_bytes = audio_pcm.encode_wav(samples, 24000)
        captured_sampling = []

        class _FakeBreezeSpeaker:
            label = "Breeze-TTS-2 (vLLM-Omni)"

            def __init__(self, runtime):
                self.runtime = runtime

            def ready(self, free_gpu, hf_token=None):
                yield GenerationUpdate(None, "Preparing Breeze-TTS-2")

            def speak(self, lines, *, sampling, parallel, thread_prefix="", keep_going=False, line_instructions=None):
                from h3_app.drama3.serving.speech import SpokenLine

                captured_sampling.append((dict(sampling), dict(line_instructions or {}), parallel))
                yield [SpokenLine(key, wav_bytes, samples, 24000, "") for key, _txt, _ref, _tr in lines]

        with patch("h3_app.audio.tts.BreezeLineSpeaker", _FakeBreezeSpeaker), \
                patch("h3_models.resolve_hf_token", return_value=None):
            # Single voice with Drama 3's default temperature=2.0 -> clamped to 0.9
            updates = list(
                self.handlers.generate_soundstage_voice(
                    "Warm alto narrator", "Welcome back to the harbor.", "Auto",
                    drama3_vd.ENGINE_BREEZE, temperature=2.0, top_p=1.0, top_k=0, max_frames=8192,
                )
            )
            audio_path, transcript_upd, status = updates[-1]
            self.assertTrue(Path(audio_path).is_file())
            self.assertEqual(transcript_upd["value"], "Welcome back to the harbor.")
            self.assertIn("Voice generated", status)
            self.assertEqual(captured_sampling[0][0]["temperature"], 0.9)
            self.assertEqual(captured_sampling[0][0]["top_k"], 50)
            self.assertEqual(captured_sampling[0][1][0], "Warm alto narrator")

            # Batch "Make the missing" designs multiple speakers in one Breeze batch
            settings = (drama3_vd.ENGINE_BREEZE, 0.85, 0.95, 40, 8192)
            slots = [[UPLOAD_VOICE, False, "", "", "Auto"] for _ in range(16)]
            slots[0] = [UPLOAD_VOICE, False, "Warm narrator", "Night fell quickly.", "Auto"]
            slots[1] = [UPLOAD_VOICE, False, "Gruff captain", "Hold the line.", "Auto"]
            batch_updates = list(
                self.handlers.generate_soundstage_voices(*settings, 4, 2, True, *[v for s in slots for v in s])
            )
            self.assertIn("Generated 2 of 2", batch_updates[-1][-1])
            self.assertTrue(Path(batch_updates[-1][0]).is_file())
            self.assertTrue(Path(batch_updates[-1][3]).is_file())
            self.assertEqual(captured_sampling[1][0]["temperature"], 0.85)
            self.assertEqual(captured_sampling[1][2], 4)

            # Voice Library -> Try new voices (takes)
            takes_updates = list(
                self.handlers.generate_soundstage_voice_takes(
                    "Global/Mia", 2, "Warm narrator", "Night fell quickly.",
                    drama3_vd.ENGINE_BREEZE, temperature=2.0, top_p=1.0, top_k=30, max_frames=8192, parallel=4,
                )
            )
            *clips, choice, brief, take_status = takes_updates[-1]
            self.assertTrue(Path(clips[0]["value"]).is_file())
            self.assertTrue(Path(clips[1]["value"]).is_file())
            self.assertIn("Generated 2 of 2", take_status)
            self.assertEqual(brief["transcript"], "Night fell quickly.")


class SoundstageBreezeSpeakEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.runtime = _runtime(self.root)
        self.runtime.output_dir.mkdir(parents=True, exist_ok=True)

    def test_generate_drama3_served_auto_translates_and_speaks_with_breeze(self):
        ref_wav = self.root / "mia_ref.wav"
        tone = (0.2 * np.sin(np.linspace(0, 2 * np.pi * 220 * 1.2, int(24000 * 1.2)))).astype(np.float32)
        audio_pcm.write_wav(tone, 24000, ref_wav)
        out_wav = audio_pcm.encode_wav(tone, 24000)

        sent_payloads: list[dict] = []
        fake_server = OmniBreezeServer(self.runtime, BreezeServingSettings(backend=BACKEND_VLLM_OMNI))

        def fake_speech(payload: dict) -> bytes:
            sent_payloads.append(payload)
            return out_wav

        gemma_reply = {
            "items": [
                {
                    "id": "0",
                    "language": "en",
                    "instructions": "Whisper tensely with restrained urgency.",
                    "text": "(whispers) Keep your voice down, (sighs) they are close.",
                },
                {
                    "id": "1",
                    "language": "en",
                    "instructions": "Respond steadily with calm resolve.",
                    "text": "I know where the gate is.",
                },
            ]
        }

        request = generation_requests.Drama3Request(
            text="Mia: [hushed, uneasy] <whisper>Keep your voice down,</whisper> [sighs] they are close.\nMia: I know where the gate is.",
            voices=((0, str(ref_wav), "Reference clip words."),),
            temperature=0.9,
            top_p=0.95,
            top_k=50,
            max_frames=2048,
            parallel=4,
            retries=0,
            voice_names=((0, "Mia"),),
            script_mode="Basic",
            word_timing=False,
            title="Harbor Scene",
            tts_engine="breeze_tts2",
            breeze_translate_mode="single",
            breeze_translate_model="gemma-4-26b-a4b-it",
            breeze_guidance_scale=2.7,
            voice_descriptions=((0, "Calm alto detective"),),
        )
        validate_drama3(request)

        def fake_save_mp3(_samples, _rate, target: Path):
            target.write_bytes(b"ID3FAKE")

        with patch("h3_app.audio.serving.resolve_breeze_server", return_value=fake_server), \
                patch("h3_app.audio.serving.load_breeze_settings", return_value=fake_server.settings), \
                patch.object(fake_server, "ensure_ready", return_value=None), \
                patch.object(fake_server, "speech", side_effect=fake_speech), \
                patch("h3_app.audio.breeze_script.gemma.ask_json", return_value=gemma_reply) as mocked_gemma, \
                patch.object(drama_audio, "save_mp3", side_effect=fake_save_mp3):
            updates = list(
                drama_generate.generate_drama3_served(request, runtime=self.runtime, free_gpu=lambda: None)
            )

        self.assertEqual(mocked_gemma.call_count, 1)
        self.assertEqual(mocked_gemma.call_args.kwargs["model"], "gemma-4-26b-a4b-it")
        self.assertEqual(len(sent_payloads), 2)
        # Clone + Voice Direction + official Breeze audio tags
        by_input = {p["input"]: p for p in sent_payloads}
        self.assertIn("(whispers) Keep your voice down, (sighs) they are close.", by_input)
        p0 = by_input["(whispers) Keep your voice down, (sighs) they are close."]
        self.assertEqual(p0["instructions"], "Whisper tensely with restrained urgency.")
        self.assertEqual(p0["ref_text"], "Reference clip words.")
        self.assertTrue(p0["ref_audio"].startswith("data:audio/wav;base64,"))
        self.assertEqual(p0["extra_params"]["guidance_scale"], 2.7)

        # Final output snapshot preserves canonical Drama 3 text AND records Breeze metadata
        final = updates[-1]
        self.assertIsNotNone(final.output)
        self.assertIn("Breeze-TTS-2", final.status)
        out_path = Path(final.output["value"] if isinstance(final.output, dict) else final.output)
        snap = result_settings(out_path)
        self.assertEqual(snap["tts_engine"], "breeze_tts2")
        self.assertEqual(snap["breeze_translate_mode"], "single")
        self.assertEqual(snap["breeze_translate_model"], "gemma-4-26b-a4b-it")
        self.assertIn("[hushed, uneasy]", snap["chunks"][0]["text"])
        self.assertEqual(snap["chunks"][0]["breeze_instructions"], "Whisper tensely with restrained urgency.")
        self.assertIn("(whispers)", snap["chunks"][0]["breeze_text"])

        # result_payload surfaces Breeze metadata cleanly for Mix & review inspector
        view = result_payload(out_path, snap)
        self.assertEqual(view["tts_engine"], "breeze_tts2")
        self.assertEqual(view["takes"][0]["breeze_instructions"], "Whisper tensely with restrained urgency.")

    def test_cache_dir_prefers_h3_workspace_dir_with_legacy_fallback(self):
        legacy_dir = self.runtime.outputs_dir / ".h3-workspace" / "breeze_script_cache"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        items = [{"id": "0", "speaker": "Mia", "text": "[softly] Stay quiet.", "cast_hint": ""}]
        ckey = breeze_script._cache_key("Mia", "", "[softly] Stay quiet.", "", mode="single", model="gemma-4-26b-a4b-it")
        (legacy_dir / f"{ckey}.json").write_text(
            json.dumps({"id": "0", "language": "en", "instructions": "Whisper softly.", "text": "Stay quiet."}),
            encoding="utf-8",
        )
        ws_dir = self.root / "persisted_ws"
        with patch.dict(os.environ, {"H3_WORKSPACE_DIR": str(ws_dir)}), \
                patch("h3_app.audio.breeze_script.gemma.ask_json") as mocked:
            adapted = breeze_script.adapt_drama3_lines_for_breeze(
                items,
                runtime=self.runtime,
                mode="single",
                model="gemma-4-26b-a4b-it",
                translate_all_lines=True,
            )
        mocked.assert_not_called()
        self.assertEqual(adapted[0].source_mode, "cache")
        self.assertEqual(adapted[0].instructions, "Whisper softly.")
        self.assertTrue((ws_dir / "breeze_script_cache" / f"{ckey}.json").is_file())

    def test_regenerate_breeze_line_reuses_saved_translation_and_handles_settings_change(self):
        from dataclasses import replace

        ref_wav = self.root / "mia_regen_ref.wav"
        tone = (0.2 * np.sin(np.linspace(0, 2 * np.pi * 220 * 1.2, int(24000 * 1.2)))).astype(np.float32)
        audio_pcm.write_wav(tone, 24000, ref_wav)
        out_wav = audio_pcm.encode_wav(tone, 24000)

        sent_payloads: list[dict] = []
        fake_server = OmniBreezeServer(self.runtime, BreezeServingSettings(backend=BACKEND_VLLM_OMNI))

        def fake_speech(payload: dict) -> bytes:
            sent_payloads.append(payload)
            return out_wav

        gemma_reply = {
            "items": [
                {"id": "0", "language": "en", "instructions": "Speak softly.", "text": "First line."},
                {"id": "1", "language": "en", "instructions": "Speak steadily.", "text": "Second line."},
            ]
        }
        request = generation_requests.Drama3Request(
            text="Mia: [softly] First line.\nMia: Second line.",
            voices=((0, str(ref_wav), "Reference clip words."),),
            temperature=0.9,
            top_p=0.95,
            top_k=50,
            max_frames=2048,
            parallel=2,
            retries=0,
            voice_names=((0, "Mia"),),
            script_mode="Basic",
            word_timing=False,
            title="Regen Scene",
            tts_engine="breeze_tts2",
            breeze_translate_mode="single",
            breeze_translate_model="gemma-4-26b-a4b-it",
            breeze_guidance_scale=2.5,
        )

        def fake_save_mp3(_samples, _rate, target: Path):
            target.write_bytes(b"ID3FAKE")

        with patch("h3_app.audio.serving.resolve_breeze_server", return_value=fake_server), \
                patch("h3_app.audio.serving.load_breeze_settings", return_value=fake_server.settings), \
                patch.object(fake_server, "ensure_ready", return_value=None), \
                patch.object(fake_server, "speech", side_effect=fake_speech), \
                patch("h3_app.audio.breeze_script.gemma.ask_json", return_value=gemma_reply) as mocked_gemma, \
                patch.object(drama_audio, "save_mp3", side_effect=fake_save_mp3):
            first_updates = list(
                drama_generate.generate_drama3_served(request, runtime=self.runtime, free_gpu=lambda: None)
            )
            self.assertEqual(mocked_gemma.call_count, 1)
            self.assertEqual(len(sent_payloads), 2)
            first_out = Path(first_updates[-1].output["value"])
            first_snap = result_settings(first_out)
            first_keys = [c["take"] for c in first_snap["chunks"]]

            # Wipe breeze_script_cache so regeneration cannot rely on disk translation cache.
            cache_dir = breeze_script._cache_dir(self.runtime)
            for item in cache_dir.glob("*.json"):
                item.unlink()

            # 1. Regenerating line 0 reuses saved Breeze translations with ZERO LLM calls and 1 speech call.
            sent_payloads.clear()
            regen_req = replace(
                request,
                regenerate=(first_keys[0],),
                previous_result=str(first_out),
                breeze_translate_mode="line_by_line",
                breeze_translate_model="gemma-4-31b-it",
            )
            regen_updates = list(
                drama_generate.generate_drama3_served(regen_req, runtime=self.runtime, free_gpu=lambda: None)
            )
            self.assertEqual(mocked_gemma.call_count, 1)
            self.assertEqual(len(sent_payloads), 1)
            self.assertEqual(sent_payloads[0]["input"], "First line.")
            self.assertEqual(sent_payloads[0]["instructions"], "Speak softly.")
            regen_out = Path(regen_updates[-1].output["value"])
            regen_snap = result_settings(regen_out)
            self.assertEqual([c["reused"] for c in regen_snap["chunks"]], [False, True])
            self.assertEqual([c["take"] for c in regen_snap["chunks"]], first_keys)

            # 2. Regenerating line 0 after tweaking guidance_scale still regenerates ONLY line 0 and reuses line 1.
            sent_payloads.clear()
            tweaked_req = replace(
                request,
                regenerate=(first_keys[0],),
                previous_result=str(regen_out),
                breeze_guidance_scale=3.2,
            )
            tweaked_updates = list(
                drama_generate.generate_drama3_served(tweaked_req, runtime=self.runtime, free_gpu=lambda: None)
            )
            self.assertEqual(mocked_gemma.call_count, 1)
            self.assertEqual(len(sent_payloads), 1)
            self.assertEqual(sent_payloads[0]["extra_params"]["guidance_scale"], 3.2)
            tweaked_snap = result_settings(Path(tweaked_updates[-1].output["value"]))
            self.assertEqual([c["reused"] for c in tweaked_snap["chunks"]], [False, True])
            self.assertEqual(tweaked_snap["chunks"][1]["take"], first_keys[1])

    def test_speak_with_skip_mode_strips_drama3_tags_and_skips_llm(self):
        ref_wav = self.root / "mia_skip_ref.wav"
        tone = (0.2 * np.sin(np.linspace(0, 2 * np.pi * 220 * 1.2, int(24000 * 1.2)))).astype(np.float32)
        audio_pcm.write_wav(tone, 24000, ref_wav)
        out_wav = audio_pcm.encode_wav(tone, 24000)

        sent_payloads: list[dict] = []
        fake_server = OmniBreezeServer(
            self.runtime,
            BreezeServingSettings(backend=BACKEND_VLLM_OMNI, omni_port=8091),
        )

        def fake_speech(payload: dict) -> bytes:
            sent_payloads.append(payload)
            return out_wav

        request = generation_requests.Drama3Request(
            text="Mia: [softly] <whisper>Keep moving</whisper>, [sighs] (laughs) right now.",
            voices=((0, str(ref_wav), "Reference clip words."),),
            temperature=0.9,
            top_p=0.95,
            top_k=50,
            max_frames=2048,
            parallel=1,
            retries=0,
            voice_names=((0, "Mia"),),
            script_mode="Basic",
            word_timing=False,
            title="Skip Scene",
            tts_engine="breeze_tts2",
            breeze_translate_mode="skip",
            breeze_translate_model="gemma-4-26b-a4b-it",
            breeze_guidance_scale=2.5,
        )
        validate_drama3(request)

        def fake_save_mp3(_samples, _rate, target: Path):
            target.write_bytes(b"ID3FAKE")

        with patch("h3_app.audio.serving.resolve_breeze_server", return_value=fake_server), \
                patch("h3_app.audio.serving.load_breeze_settings", return_value=fake_server.settings), \
                patch.object(fake_server, "ensure_ready", return_value=None), \
                patch.object(fake_server, "speech", side_effect=fake_speech), \
                patch("h3_app.audio.breeze_script.gemma.ask_json") as mocked_gemma, \
                patch("h3_app.audio.breeze_script.common.write_prompt") as mocked_writer, \
                patch.object(drama_audio, "save_mp3", side_effect=fake_save_mp3):
            updates = list(
                drama_generate.generate_drama3_served(request, runtime=self.runtime, free_gpu=lambda: None)
            )

        mocked_gemma.assert_not_called()
        mocked_writer.assert_not_called()
        self.assertEqual(len(sent_payloads), 1)
        self.assertEqual(sent_payloads[0]["input"], "Keep moving, (laughs) right now.")
        self.assertNotIn("instructions", sent_payloads[0])
        out_path = Path(updates[-1].output["value"])
        snap = result_settings(out_path)
        self.assertEqual(snap["breeze_translate_mode"], "skip")
        self.assertNotIn("breeze_translate_model", snap)

    def test_omni_breeze_server_wakes_sleeping_process_before_health_check(self):
        server = OmniBreezeServer(self.runtime, BreezeServingSettings(backend=BACKEND_VLLM_OMNI))
        server.process = Mock()
        server.process.poll.return_value = None
        server.sleeping = True
        calls: list[str] = []

        def fake_wake():
            calls.append("wake")
            server.sleeping = False

        def fake_healthy():
            calls.append("healthy")
            return not server.sleeping

        with patch.object(server, "wake", side_effect=fake_wake), \
                patch.object(server, "healthy", side_effect=fake_healthy), \
                patch("h3_app.audio.serving.omni_client.is_cpu_only", return_value=False):
            server.ensure_ready(lambda: None)

        self.assertEqual(calls, ["wake", "healthy"])
        self.assertFalse(server.sleeping)


class SoundstagePageBreezeApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        self.output_dir = self.root / "output"
        self.clips = self.output_dir / "h3" / ".soundstage" / "clips"
        self.clips.mkdir(parents=True)
        (self.clips / "mia.wav").write_bytes(b"RIFF")
        self.takes = self.root / "takes"
        self.takes.mkdir()
        self.speak_calls = []

        def fake_generate(*values, publish, **kwargs):
            self.speak_calls.append((values, kwargs))
            out = self.output_dir / "drama3" / f"out_{uuid.uuid4().hex}.mp3"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"ID3")
            write_snapshot(out, {"family": SOUNDSTAGE_FAMILY, "settings": {"duration": 1.0, "chunks": [], "sounds": []}})
            yield GenerationUpdate(str(out), "Done.")

        actions = SimpleNamespace(
            generate_soundstage=fake_generate,
            remix_soundstage=fake_generate,
            regenerate_soundstage_line=fake_generate,
            generate_soundstage_voice=lambda *a: iter(()),
            generate_soundstage_voices=lambda *a: iter(()),
            generate_soundstage_sound=lambda *a: iter(()),
            generate_soundstage_sounds=lambda *a: iter(()),
            transcribe_soundstage_voice=lambda *a: ("", ""),
            prepare_soundstage_cast=lambda *a: iter(()),
            generate_soundstage_voice_takes=lambda *a: iter(()),
            enhance_soundstage_text=lambda *a: (),
            copy_soundstage_writer_prompt=lambda *a: "",
            apply_soundstage_writer_reply=lambda *a: (),
            sync_soundstage_script_sounds=None,
            repair_soundstage_words=None,
            load_soundstage_example=None,
            load_soundstage_example_zh=None,
            load_soundstage_example_zh_latest=None,
        )
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_soundstage_page(
            app, actions, store=self.store, output_dir=self.output_dir,
            takes_dir=lambda: self.takes,
        )
        self.client = TestClient(app)

    def test_boot_cast_settings_and_speak_forward_breeze_options(self):
        boot = self.client.get(f"{API}/boot").json()
        self.assertIn("Breeze-TTS-2", boot["voice_engines"])
        self.assertEqual([e["id"] for e in boot["tts_engines"]], ["drama3", "s2_pro", "breeze_tts2"])
        self.assertEqual([m["id"] for m in boot["breeze_translate"]["modes"]], ["single", "line_by_line", "skip"])
        self.assertEqual(boot["breeze_translate"]["default_mode"], "single")
        self.assertEqual(boot["breeze_translate"]["default_model"], "gemma-4-26b-a4b-it")
        self.assertEqual(boot["breeze_translate"]["default_model_by_mode"]["single"], "gemma-4-26b-a4b-it")
        self.assertEqual(boot["breeze_translate"]["default_model_by_mode"]["line_by_line"], "gemma-4-31b-it")
        self.assertIn("gemma-4-26b-a4b-it", boot["breeze_translate"]["models"])
        self.assertIn("gemma-4-31b-it", boot["breeze_translate"]["models"])

        self.store.save_soundstage_project(
            "Harbor",
            {
                "text": "Mia: [softly] Hello.",
                "shown_slots": 1,
                "voice_0_save_name": "Mia",
                "voice_0_description": "Calm alto detective",
                "voice_0_audio": "mia.wav",
                "voice_0_transcript": "Hello.",
            },
        )
        # Cast voice generator accepts Breeze-TTS-2
        cast_res = self.client.patch(
            f"{API}/project/cast-settings", params={"name": "Harbor"}, json={"voice_engine": "Breeze-TTS-2"}
        )
        self.assertEqual(cast_res.status_code, 200, cast_res.text)
        self.assertEqual(cast_res.json()["cast_settings"]["voice_engine"], "Breeze-TTS-2")

        # Speech settings save Breeze engine, line_by_line mode, gemma-4-31b-it, guidance scale
        set_res = self.client.patch(
            f"{API}/project/settings",
            params={"name": "Harbor"},
            json={
                "tts_engine": "breeze_tts2",
                "breeze_translate_mode": "line_by_line",
                "breeze_translate_model": "gemma-4-31b-it",
                "breeze_guidance_scale": 3.0,
            },
        )
        self.assertEqual(set_res.status_code, 200, set_res.text)
        saved = set_res.json()["settings"]
        self.assertEqual(saved["tts_engine"], "breeze_tts2")
        self.assertEqual(saved["breeze_translate_mode"], "line_by_line")
        self.assertEqual(saved["breeze_translate_model"], "gemma-4-31b-it")
        self.assertEqual(saved["breeze_guidance_scale"], 3.0)

        # Skip mode is accepted and saved cleanly
        skip_res = self.client.patch(
            f"{API}/project/settings", params={"name": "Harbor"}, json={"breeze_translate_mode": "skip"}
        )
        self.assertEqual(skip_res.status_code, 200, skip_res.text)
        self.assertEqual(skip_res.json()["settings"]["breeze_translate_mode"], "skip")

        # Restore line_by_line before speak test below
        self.client.patch(
            f"{API}/project/settings", params={"name": "Harbor"}, json={"breeze_translate_mode": "line_by_line"}
        )

        # Invalid choice rejected cleanly
        bad_res = self.client.patch(
            f"{API}/project/settings", params={"name": "Harbor"}, json={"breeze_translate_mode": "invalid"}
        )
        self.assertNotEqual(bad_res.status_code, 200)

        # Speak forwards Breeze translation settings + cast hints + writer config
        speak_res = self.client.post(
            f"{API}/speak",
            params={"name": "Harbor"},
            json={"action": "generate", "writer": {"gemini_api_key": "sess-key"}},
        )
        self.assertEqual(speak_res.status_code, 200, speak_res.text)
        for _ in range(200):
            run = self.client.get(f"{API}/run", params={"name": "Harbor"}).json()["run"]
            if run and not run["active"]:
                break
            time.sleep(0.02)
        self.assertIsNone(run["error"])
        self.assertEqual(len(self.speak_calls), 1)
        _vals, kwargs = self.speak_calls[0]
        self.assertEqual(kwargs["tts_engine"], "breeze_tts2")
        self.assertEqual(kwargs["breeze_translate_mode"], "line_by_line")
        self.assertEqual(kwargs["breeze_translate_model"], "gemma-4-31b-it")
        self.assertEqual(kwargs["breeze_guidance_scale"], 3.0)
        self.assertEqual(kwargs["voice_descriptions"], ((0, "Calm alto detective"),))
        self.assertEqual(kwargs["writer_config"], {"gemini_api_key": "sess-key"})


class BreezeOmniCacheEnvTests(unittest.TestCase):
    def test_vllm_omni_sets_profile_scoped_persistent_compile_caches(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = _runtime(root)
            fake_python = root / "breeze-venv" / "bin" / "python"
            fake_python.parent.mkdir(parents=True)
            fake_python.write_text("", encoding="utf-8")
            weights_dir = root / "weights"
            weights_dir.mkdir()
            settings = BreezeServingSettings(backend=BACKEND_VLLM_OMNI, omni_url="", omni_port=8099)
            server = OmniBreezeServer(runtime, settings)

            launched_envs: list[dict[str, str]] = []

            def fake_popen(_cmd, **kwargs):
                launched_envs.append(dict(kwargs["env"]))
                proc = Mock()
                proc.poll.return_value = None
                return proc

            for profile, expected_sub in (("default", ()), ("b200", ("b200",))):
                launched_envs.clear()
                server.process = None
                with (
                    patch.dict(os.environ, {"H3_GPU_PROFILE": profile}, clear=False),
                    patch("h3_app.audio.serving.omni_client.worker_env.prepare_venv", return_value=fake_python),
                    patch.object(server, "_ensure_local_weights", return_value=weights_dir),
                    patch("h3_app.audio.serving.omni_client.subprocess.Popen", side_effect=fake_popen),
                    patch.object(server, "healthy", return_value=True),
                    patch("h3_app.audio.serving.omni_client.persist_caches") as persist,
                ):
                    server.ensure_ready(lambda: None, evict=False)
                persist.assert_called_once()
                self.assertEqual(len(launched_envs), 1)
                env = launched_envs[0]
                expected_base = server.data_dir / "cache"
                for part in expected_sub:
                    expected_base = expected_base / part
                for key, folder in (
                    ("TRITON_CACHE_DIR", "triton"),
                    ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"),
                    ("CUDA_CACHE_PATH", "cuda"),
                    ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
                    ("VLLM_CACHE_ROOT", "vllm"),
                    ("XDG_CACHE_HOME", "xdg"),
                ):
                    self.assertEqual(env[key], str(expected_base / folder), (profile, key))
                self.assertEqual(env["CUDA_CACHE_MAXSIZE"], "2147483648")

    def test_vllm_omni_scopes_sleep_mode_per_stage_override(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = _runtime(root)
            fake_python = root / "breeze-venv" / "bin" / "python"
            fake_python.parent.mkdir(parents=True)
            fake_python.write_text("", encoding="utf-8")
            weights_dir = root / "weights"
            weights_dir.mkdir()

            launched_cmds: list[list[str]] = []
            launched_envs: list[dict[str, str]] = []

            def fake_popen(cmd, **kwargs):
                launched_cmds.append(list(cmd))
                launched_envs.append(dict(kwargs["env"]))
                proc = Mock()
                proc.poll.return_value = None
                return proc

            # sleep_mode="auto" must use --stage-overrides instead of flat --enable-sleep-mode
            auto_server = OmniBreezeServer(
                runtime,
                BreezeServingSettings(backend=BACKEND_VLLM_OMNI, omni_url="", omni_port=8099, sleep_mode="auto"),
            )
            with (
                patch("h3_app.audio.serving.omni_client.worker_env.prepare_venv", return_value=fake_python),
                patch.object(auto_server, "_ensure_local_weights", return_value=weights_dir),
                patch("h3_app.audio.serving.omni_client.subprocess.Popen", side_effect=fake_popen),
                patch.object(auto_server, "healthy", return_value=True),
                patch("h3_app.audio.serving.omni_client.persist_caches"),
            ):
                auto_server.ensure_ready(lambda: None, evict=False)
            self.assertEqual(len(launched_cmds), 1)
            auto_cmd = launched_cmds[0]
            self.assertNotIn("--enable-sleep-mode", auto_cmd)
            self.assertIn("--stage-overrides", auto_cmd)
            overrides_idx = auto_cmd.index("--stage-overrides") + 1
            self.assertEqual(
                json.loads(auto_cmd[overrides_idx]),
                {"0": {"enable_sleep_mode": True}, "1": {"enable_sleep_mode": True}},
            )
            self.assertEqual(launched_envs[0].get("VLLM_SERVER_DEV_MODE"), "1")

            # sleep_mode="off" must omit both --enable-sleep-mode and --stage-overrides
            launched_cmds.clear()
            launched_envs.clear()
            off_server = OmniBreezeServer(
                runtime,
                BreezeServingSettings(backend=BACKEND_VLLM_OMNI, omni_url="", omni_port=8099, sleep_mode="off"),
            )
            clean_env = {k: v for k, v in os.environ.items() if k != "VLLM_SERVER_DEV_MODE"}
            with (
                patch.dict(os.environ, clean_env, clear=True),
                patch("h3_app.audio.serving.omni_client.worker_env.prepare_venv", return_value=fake_python),
                patch.object(off_server, "_ensure_local_weights", return_value=weights_dir),
                patch("h3_app.audio.serving.omni_client.subprocess.Popen", side_effect=fake_popen),
                patch.object(off_server, "healthy", return_value=True),
                patch("h3_app.audio.serving.omni_client.persist_caches"),
            ):
                off_server.ensure_ready(lambda: None, evict=False)
            self.assertEqual(len(launched_cmds), 1)
            off_cmd = launched_cmds[0]
            self.assertNotIn("--enable-sleep-mode", off_cmd)
            self.assertNotIn("--stage-overrides", off_cmd)
            self.assertNotIn("VLLM_SERVER_DEV_MODE", launched_envs[0])


if __name__ == "__main__":
    unittest.main()
