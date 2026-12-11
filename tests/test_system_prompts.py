"""Contracts for system prompt files, mode slicing, JSON output mode, and retry plumbing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from h3_app.config import PROMPT_SYSTEM_FILES, RuntimeConfig
from h3_app.soundstage import effect_enhancement, visual_plan
from h3_app.drama3.serving.planner import AUDIBLE_EVENTS
from h3_app.dubbing import gemini as dub_gemini
from h3_app.prompt_writers import common, soundstage as soundstage_writer, h3 as h3_writer
from h3_app.take_review import TAKE_REVIEW_INSTRUCTIONS

ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = ROOT / "prompts"


class SystemPromptCatalogAndContentTests(unittest.TestCase):
    def test_prompt_system_catalog_covers_every_prompt_file_on_disk(self) -> None:
        disk_files = {path.name for path in PROMPTS_DIR.glob("*.txt")}
        self.assertEqual(set(PROMPT_SYSTEM_FILES.values()), disk_files)
        runtime = RuntimeConfig(
            script_dir=ROOT,
            comfy_url="http://127.0.0.1:8188",
            comfy_dir=ROOT / "ComfyUI",
            models_config=ROOT / "h3_models.json",
            outputs_dir=ROOT / "outputs",
        )
        for target, path in runtime.prompt_systems.items():
            with self.subTest(target=target):
                self.assertTrue(path.is_file(), f"Missing file for {target}: {path}")
                self.assertTrue(common.read_system_prompt(path, target))

    def test_qwen_prompt_aligns_with_native_conventions_without_midjourney_flags(self) -> None:
        rules = (PROMPTS_DIR / "prompt_qwen_image21.txt").read_text(encoding="utf-8")
        # Must explicitly forbid CLI flags rather than instructing the writer to append them.
        self.assertNotIn("finish the prompt with the reduced output aspect ratio", rules)
        self.assertNotIn("--stylize high", rules)
        self.assertNotIn("strictly no pseudo-glyphs, gibberish lettering", rules)
        self.assertIn("do not use an <image1> tag", rules)
        self.assertIn(
            "This is an RGBA image with transparency. <description>. "
            "The image has alpha channel and the background is transparent.",
            rules,
        )

    def test_h3_mode_slicing_selects_only_relevant_sections_and_supports_custom_files(self) -> None:
        prompt_path = PROMPTS_DIR / "prompt.txt"
        t2v = common.read_h3_system_prompt(prompt_path, mode="Text to video")
        fl2v = common.read_h3_system_prompt(prompt_path, mode="First / last frame")
        ref2v = common.read_h3_system_prompt(prompt_path, mode="Reference media")
        no_pack = common.read_h3_system_prompt(
            prompt_path, mode="Text to video", include_output_packaging=False
        )
        self.assertIn("Output Packaging", t2v)
        self.assertNotIn("Output Packaging", no_pack)
        self.assertNotIn("Full-Reference Mode (Ref2VA)", t2v)
        self.assertNotIn("Base-Mode Alignment & Frame Conditioning", t2v)
        self.assertIn("Base-Mode Alignment & Frame Conditioning", fl2v)
        self.assertNotIn("Full-Reference Mode (Ref2VA)", fl2v)
        self.assertIn("Full-Reference Mode (Ref2VA)", ref2v)
        self.assertNotIn("Base-Mode Alignment & Frame Conditioning", ref2v)
        self.assertNotIn("Section 31", TAKE_REVIEW_INSTRUCTIONS)

        with TemporaryDirectory() as directory:
            custom = Path(directory) / "custom_prompt.txt"
            custom.write_text("Custom H3 rules v1", encoding="utf-8")
            self.assertEqual(common.read_h3_system_prompt(custom, mode="Text to video"), "Custom H3 rules v1")
            custom.write_text("Custom H3 rules v2 updated", encoding="utf-8")
            self.assertEqual(common.read_system_prompt(custom, "MiniMax H3"), "Custom H3 rules v2 updated")

    def test_drama3_basic_mode_strips_advanced_staging_and_guided_direction_lists_all_events(self) -> None:
        soundstage_path = PROMPTS_DIR / "prompt_soundstage.txt"
        basic = soundstage_writer.read_soundstage_system_prompt(soundstage_path, script_mode="Basic")
        advanced = soundstage_writer.read_soundstage_system_prompt(soundstage_path, script_mode="Advanced")
        self.assertLess(len(basic), int(len(advanced) * 0.58))
        self.assertNotIn("Advanced Sound & Vocal Staging", basic)
        self.assertNotIn("coastal_storm", basic)
        self.assertIn("Basic preserved prose (Chinese):", basic)
        self.assertIn("Final checks:", basic)
        self.assertIn("Advanced Sound & Vocal Staging", advanced)
        self.assertNotIn("DRAMA3_ADVANCED", advanced)

        guided_dir = (PROMPTS_DIR / "prompt_soundstage_guided_direction.txt").read_text(encoding="utf-8")
        event_line = next(line for line in guided_dir.splitlines() if line.startswith("- event (optional):"))
        offered = {item.strip().rstrip(".") for item in event_line.split("only one of:", 1)[1].split(",")}
        self.assertEqual(offered, set(AUDIBLE_EVENTS))


class WriterPlumbingAndBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prompt_file = self.root / "sys.txt"
        self.prompt_file.write_text("System rules.", encoding="utf-8")
        self.audio = self.root / "sample.wav"
        self.audio.write_bytes(b"RIFFfakewav")

    def test_write_prompt_preserves_retry_context_with_request_text_and_sets_json_mode(self) -> None:
        calls = []

        class FakeSession:
            def __init__(self, _key: str):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def file_part(self, path: Path) -> dict:
                return {"fileData": {"fileUri": str(path)}}

            def generate(self, model: str, parts: list[dict], *, system_prompt: str, generation_config: dict):
                calls.append((model, parts, system_prompt, generation_config))
                return {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}

        with patch.object(common.gemini, "Session", FakeSession):
            reply, status = common.write_prompt(
                prompt="ignored",
                request_text='{"shot": "shot_1"}',
                context="Your previous JSON reply failed validation: bad field.",
                model=common.GEMINI_PROMPT_MODELS[0],
                temporary_api_key="gem-key",
                target="Sound Stage shot effects",
                system_path=self.prompt_file,
                media_values=(("<Audio 1>", self.audio),),
                temperature=0.3,
                json_output=True,
            )
        self.assertEqual(reply, '{"ok": true}')
        self.assertIn("Enhanced", status)
        _model, parts, _sys, gen_config = calls[0]
        self.assertIn('{"shot": "shot_1"}', parts[0]["text"])
        self.assertIn("Your previous JSON reply failed validation: bad field.", parts[0]["text"])
        self.assertEqual(parts[1]["text"], "The next uploaded audio is <Audio 1>.")
        self.assertEqual(gen_config["responseMimeType"], "application/json")
        self.assertEqual(gen_config["temperature"], 0.3)

    @patch("openai.OpenAI")
    def test_openai_json_mode_falls_back_cleanly_on_bad_request(self, client: Mock) -> None:
        import httpx
        from openai import BadRequestError

        response = httpx.Response(400, request=httpx.Request("POST", "https://api.openai.com/v1"))
        ok_reply = Mock(choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": 1}'))])
        create = client.return_value.chat.completions.create
        create.side_effect = [
            BadRequestError("Unsupported parameter: response_format", response=response, body=None),
            ok_reply,
        ]
        with patch.dict(os.environ, {"OPENAI_BASE_URL": ""}):
            reply, _status = common.write_prompt(
                prompt="make json",
                request_text="payload",
                context="retry hint",
                model="unused",
                temporary_api_key="",
                openai_api_key="oa-key",
                backend="OpenAI-compatible",
                target="Test",
                system_path=self.prompt_file,
                media_values=(),
                temperature=0.3,
                json_output=True,
            )
        self.assertEqual(reply, '{"ok": 1}')
        self.assertEqual(create.call_count, 2)
        first_kwargs = create.call_args_list[0].kwargs
        second_kwargs = create.call_args_list[1].kwargs
        self.assertEqual(first_kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(first_kwargs["temperature"], 0.3)
        self.assertIn("retry hint", first_kwargs["messages"][1]["content"][0]["text"])
        self.assertNotIn("response_format", second_kwargs)
        self.assertNotIn("temperature", second_kwargs)

    def test_visual_plan_retry_delivers_validation_error_on_second_attempt(self) -> None:
        runtime = SimpleNamespace(prompt_systems={"Sound Stage visuals": PROMPTS_DIR / "prompt_soundstage_visuals.txt"})
        settings = {
            "duration": 8.0,
            "title": "Test",
            "chunks": [{"name": "Mia", "text": "Look ahead.", "start": 0.0, "end": 4.0}],
        }
        valid_plan = json.dumps({
            "characters": {},
            "props": {},
            "locations": {"road": "wet asphalt road at dusk"},
            "shots": [{
                "cue": 0, "offset": 0, "transition": "cut", "effects": [],
                "beat": "Road ahead.",
                "prompt": "Wide shot down @road(empty wet lanes) with no people visible.",
            }],
        })
        contexts = []

        def fake_write(**kwargs):
            contexts.append(kwargs["context"])
            return ("{not valid json", "ok") if len(contexts) == 1 else (valid_plan, "ok")

        with patch.object(visual_plan, "write_prompt", side_effect=fake_write):
            plan, shots = visual_plan.plan_shots(
                settings, 1, common.GEMINI_PROMPT_MODELS[0], "k", "Gemini", "", "", None, runtime=runtime
            )
        self.assertEqual(len(shots), 1)
        self.assertEqual(contexts[0], "")
        self.assertIn("Your previous JSON shot plan failed validation", contexts[1])

    @patch("openai.OpenAI")
    def test_h3_audio_format_omits_dummy_32x32_and_separates_writer_context(self, client: Mock) -> None:
        client.return_value.chat.completions.create.return_value = Mock(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Enhanced <Audio 1> prompt"))]
        )
        runtime = SimpleNamespace(prompt_system_path=PROMPTS_DIR / "prompt.txt")
        with patch.dict(os.environ, {"OPENAI_BASE_URL": ""}):
            result, status = h3_writer.enhance_h3_prompt(
                'She speaks with <Audio 1>: "Wait."',
                "OpenAI-compatible",
                "", 1024, 0.6, 0.9, True, 0,
                "unused", "", "oa-key",
                "First / last frame",
                None, None,
                None, None, None, None, None, None, None, None, None,
                None, None, None,
                None, None, None,
                6.0, 1280, 720,
                "Audio", 1,
                "voice.wav", None, None,
                runtime=runtime,
            )
        self.assertEqual(result, "Enhanced <Audio 1> prompt")
        self.assertIn("Enhanced with", status)
        sent_text = client.return_value.chat.completions.create.call_args.kwargs["messages"][1]["content"][0]["text"]
        self.assertIn("Result format: Audio", sent_text)
        self.assertNotIn("32x32", sent_text)
        self.assertIn("Writer context:\nFL2VA voice-reference context", sent_text)
        self.assertNotIn("User prompt:", sent_text)
        self.assertLess(sent_text.index("Writer context:"), sent_text.index("User text:"))

    def test_dubbing_gemini_sends_dedicated_system_instruction(self) -> None:
        session = Mock()
        session.generate.return_value = {"candidates": [{"content": {"parts": [{"text": '["Bonjour"]'}]}}]}
        out = dub_gemini._generate(session, dub_gemini.GEMINI_PROMPT_MODELS[0], [{"text": "Translate"}], json_reply=True)
        self.assertEqual(out, '["Bonjour"]')
        kwargs = session.generate.call_args.kwargs
        self.assertEqual(kwargs["system_prompt"], dub_gemini.DUBBING_SYSTEM_PROMPT)
        self.assertEqual(kwargs["generation_config"]["responseMimeType"], "application/json")


if __name__ == "__main__":
    unittest.main()
