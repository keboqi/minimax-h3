"""End-to-end tests for the storyboard-workshop skill CLI and conditioning media helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SKILL_SCRIPTS = _REPO_ROOT / ".agents" / "skills" / "storyboard-workshop" / "scripts"
if str(_SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SKILL_SCRIPTS))

import conditioning_media as cm
import storyboard_sync as ss


def _make_png(path: Path, color: tuple[int, int, int] = (40, 120, 200), size: tuple[int, int] = (320, 180)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "PNG")
    return path


def _make_wav(path: Path) -> Path:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 2400)
    return path


def _valid_ref2va_prompt() -> str:
    return (
        "subject_definitions:\n"
        "<Subject 1> is Mara from <Picture 1>, a 32-year-old harbor keeper in a waxed canvas coat.\n"
        "<Subject 2> is the empty stone lighthouse interior from <Picture 2>.\n"
        "<Audio 1> is the voice-timbre reference for <Subject 1> (S1), containing a spoken English vocal layer.\n\n"
        "summary:\n"
        "[reference generation + audio reference] The target video shows <Subject 1> entering <Subject 2> "
        "and speaking one brief line using <Audio 1> as the voice-timbre reference.\n\n"
        "retention_analysis:\n"
        "<Subject 1> (appears in [Shot 1]): fully_preserved - face, hair, and canvas coat retained.\n"
        "<Subject 2> (appears in [Shot 1]): partially_preserved - stone staircase and warm lantern light retained.\n"
        "<Audio 1>: reference - vocal timbre guides <Subject 1> dialogue delivery.\n\n"
        "detailed_description:\n"
        "Live-action 24fps cinematic film with warm practical lantern glow and cool sea mist.\n"
        "[Shot 1] Medium shot at eye level inside <Subject 2> as camera slowly pushes in. "
        "Using the voice timbre referenced from <Audio 1>, <Subject 1> (S1), the weathered harbor keeper with a calm mezzo voice, "
        "steps onto the landing and says, <d>[English] Watch the breakwater tide.</d> "
        "She closes her lips and sets the brass lantern gently onto the stone sill.\n\n"
        "overall_soundscape:\n"
        "Muted coastal wind outside thick stone walls, heavy boot steps on damp granite, and a soft metallic click of the lantern base.\n\n"
        "non_diegetic_music:\n"
        "N/A\n"
    )


def _valid_l2va_prompt(seconds: int = 6) -> str:
    return (
        f"How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) "
        f"aligns with the {seconds:05.2f}-second mark of the target video.\n\n"
        "integrated_multimodal_description: [Shot 1] Continuing smoothly from the harbor keeper at the stone sill, "
        "the camera slowly tracks right as she reaches forward, lifts the weathered iron latch, and swings the heavy door "
        "wide open onto the misty pier, settling cleanly into the exact framing and open-door pose of <Picture 1>.\n\n"
        "overall_soundscape: Creaking iron hinges, damp timber friction, and a rising rush of ocean surf as the door opens.\n\n"
        "non_diegetic_music: Subtle solo cello sustaining a low warm pedal note.\n"
    )


def _valid_t2va_prompt() -> str:
    return (
        "integrated_multimodal_description: [Shot 1] Wide exterior shot at dawn over a rocky northern breakwater. "
        "Slow tilt up from white foam curling against dark granite blocks toward amber light breaking across low storm clouds.\n\n"
        "overall_soundscape: Deep rhythmic ocean surf rolling over wet rock with distant gull calls in the morning breeze.\n\n"
        "non_diegetic_music: Gentle warm string swell fading in softly at 64 BPM.\n"
    )


class StoryboardWorkshopSkillTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory(prefix="test-sb-skill-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.ws = self.root / "ws"
        self.assets = self.root / "assets"
        self.mara_png = _make_png(self.assets / "mara.png", (180, 90, 60))
        self.hall_png = _make_png(self.assets / "hall.png", (40, 80, 120))
        self.last_png = _make_png(self.assets / "door_open.png", (80, 140, 100))
        self.voice_wav = _make_wav(self.assets / "mara_voice.wav")

    def _build_valid_spec(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "p1.txt").write_text(_valid_ref2va_prompt(), encoding="utf-8")
        (out_dir / "p2.txt").write_text(_valid_l2va_prompt(6), encoding="utf-8")
        (out_dir / "p3.txt").write_text(_valid_t2va_prompt(), encoding="utf-8")
        spec = {
            "name": "Breakwater Dawn",
            "settings": {"width": 1280, "height": 736},
            "cast": [{"name": "Mara", "image": str(self.mara_png)}],
            "scenes": [
                {
                    "key": "sc_01",
                    "title": "Lantern landing",
                    "prompt_file": "p1.txt",
                    "seconds": 6,
                    "link": "cut",
                    "mode": "Reference media",
                    "cast": ["Mara"],
                    "ref_images": [str(self.hall_png)],
                    "ref_audios": [str(self.voice_wav)],
                },
                {
                    "key": "sc_02",
                    "title": "Opening door",
                    "prompt_file": "p2.txt",
                    "seconds": 6,
                    "link": "flow",
                    "overlap": 39,
                    "mode": "First / last frame",
                    "last_image": str(self.last_png),
                },
                {
                    "key": "sc_03",
                    "title": "Breakwater sunrise",
                    "prompt_file": "p3.txt",
                    "seconds": 5,
                    "link": "cut",
                    "mode": "Text to video",
                },
            ],
        }
        spec_path = out_dir / "spec.json"
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        return spec_path

    def test_import_validate_inspect_export_and_inplace_update_preserves_takes(self) -> None:
        spec_path = self._build_valid_spec(self.root / "spec_in")
        self.assertEqual(
            ss.main(["import-spec", "--workspace", str(self.ws), "--spec", str(spec_path)]),
            0,
        )

        # Validation passes with 0 errors
        board_id, board_name, errors, warnings = ss._validate_storyboard(self.ws, "Breakwater Dawn")
        self.assertEqual(board_name, "Breakwater Dawn")
        self.assertEqual(errors, [], f"Unexpected errors: {errors}")

        # Inspect + conditioning contact sheets
        sheets_dir = self.root / "sheets"
        self.assertEqual(
            ss.main(["inspect", "--workspace", str(self.ws), "--project", board_id, "--sheets", str(sheets_dir)]),
            0,
        )
        self.assertTrue((sheets_dir / "conditioning_sheet_1.jpg").is_file())

        # Simulate a rendered take on Scene 1 and Scene 3, AND strip scene keys (as if created in UI)
        store, runtime, service = ss._make_runtime(self.ws)
        board = service.load("local", board_id)
        fake_vid_1 = runtime.output_dir / "h3/.storyboard" / board_id / "take1.mp4"
        fake_vid_3 = runtime.output_dir / "h3/.storyboard" / board_id / "take3.mp4"
        fake_vid_1.parent.mkdir(parents=True, exist_ok=True)
        fake_vid_1.write_bytes(b"fake-mp4-1")
        fake_vid_3.write_bytes(b"fake-mp4-3")
        from h3_app import storyboard as sb

        service.record_take(
            "local", board_id, board["scenes"][0]["id"], "tk_one",
            video=str(fake_vid_1), latents={"latent": "l1.safetensors", "prefix_frames": 0},
            seed=42, inputs=sb.scene_inputs(board, 0),
        )
        board = service.load("local", board_id)
        service.record_take(
            "local", board_id, board["scenes"][2]["id"], "tk_three",
            video=str(fake_vid_3), latents={"latent": "l3.safetensors", "prefix_frames": 0},
            seed=99, inputs=sb.scene_inputs(board, 2),
        )
        # Strip keys to verify UI-created board round-trip preserves takes via scene['id'] backfill
        service.change("local", board_id, lambda b: [sc.pop("key", None) for sc in b["scenes"]])

        # Export -> edit ONLY scene 3 prompt -> import back in place
        exp_dir = self.root / "exported"
        self.assertEqual(
            ss.main(["export-spec", "--workspace", str(self.ws), "--project", "Breakwater Dawn", "--out", str(exp_dir)]),
            0,
        )
        exp_spec = json.loads((exp_dir / "spec.json").read_text(encoding="utf-8"))
        p3_path = exp_dir / exp_spec["scenes"][2]["prompt_file"]
        p3_path.write_text(
            p3_path.read_text(encoding="utf-8").replace("morning breeze", "crisp salty dawn air"),
            encoding="utf-8",
        )
        self.assertEqual(
            ss.main([
                "import-spec", "--workspace", str(self.ws),
                "--spec", str(exp_dir / "spec.json"), "--project", board_id,
            ]),
            0,
        )

        updated = service.load("local", board_id)
        states = sb.scene_states(updated)
        # Scene 1 untouched -> STILL DONE with tk_one intact!
        self.assertEqual(states[0], sb.DONE)
        self.assertEqual(updated["scenes"][0]["in_use"], "tk_one")
        # Scene 3 prompt changed -> OUTDATED, but historical take tk_three preserved!
        self.assertEqual(states[2], sb.OUTDATED)
        self.assertEqual(updated["scenes"][2]["takes"], ["tk_three"])

    def test_validator_catches_prompt_header_binding_and_speech_defects(self) -> None:
        bad_dir = self.root / "bad_spec"
        bad_dir.mkdir(parents=True, exist_ok=True)
        # Missing alignment header, cites unbound <Picture 9>, bare speaker token, dialogue in summary
        bad_prompt = (
            "subject_definitions:\n"
            "<Subject 1> is Mara from <Picture 1>.\n\n"
            "summary:\n"
            "Bad Scene Title\n\n"
            "retention_analysis:\n"
            "<Subject 1> (appears in [Shot 1]): fully_preserved - Mara.\n\n"
            "detailed_description:\n"
            "[Shot 1] At 00:01.000, <Subject 1> looks at <Picture 9>. "
            "The speaker (S1) says, <d>[English] Hello world.</d> "
            "[Shot 2] At 00:09.000, cut to wide view.\n\n"
            "overall_soundscape:\n"
            "Quiet room with lips remain closed.\n\n"
            "non_diegetic_music:\n"
            "N/A\n"
        )
        spec = {
            "name": "Bad Board",
            "scenes": [
                {
                    "key": "s1",
                    "title": "Bad Scene Title",
                    "prompt": bad_prompt,
                    "seconds": 5,
                    "link": "cut",
                    "mode": "Reference media",
                    "ref_images": [str(self.mara_png)],
                    "ref_audios": [str(self.voice_wav)],
                }
            ],
        }
        spec_path = bad_dir / "spec.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        self.assertEqual(ss.main(["import-spec", "--workspace", str(self.ws), "--spec", str(spec_path)]), 0)

        _, _, errors, warnings = ss._validate_storyboard(self.ws, "Bad Board")
        joined_err = "\n".join(errors)
        joined_warn = "\n".join(warnings)
        self.assertIn("<Picture 9>", joined_err)
        self.assertIn("editorial scene title", joined_err)
        self.assertIn("[Shot 1]", joined_err)
        self.assertIn("00:09.000", joined_err)
        self.assertIn("bare speaker token", joined_err)
        self.assertIn("<Audio 1>", joined_err)
        self.assertIn("overall_soundscape", joined_warn)

    def test_two_way_pull_push_and_partial_overwrite_against_local_http_server(self) -> None:
        """Exercise real HTTP list -> pull (--takes none) -> local refine -> push --verify against FastAPI."""
        from fastapi import FastAPI
        import uvicorn
        from h3_app import storyboard as sb
        from h3_app.jobs import JOBS
        from h3_app.workspace_store import install_owner_cookie
        from h3_ui.project_transfer import install_project_transfer_routes
        from h3_ui.storyboard.page import install_storyboard_page
        from h3_ui.storyboard.workshop import workshop_handlers

        remote_ws = self.root / "remote_ws"
        local_ws = self.root / "local_ws"
        spec_path = self._build_valid_spec(self.root / "remote_spec")
        self.assertEqual(ss.main(["import-spec", "--workspace", str(remote_ws), "--spec", str(spec_path)]), 0)

        # Record a real take video file on remote Scene 1 so we verify partial pull+push preserves it!
        r_store, r_runtime, r_service = ss._make_runtime(remote_ws)
        remote_id, _, r_board = ss._resolve_local_board(r_store, "Breakwater Dawn")
        r_vid = r_runtime.output_dir / "h3/.storyboard" / remote_id / "remote_scene1.mp4"
        r_vid.parent.mkdir(parents=True, exist_ok=True)
        r_vid.write_bytes(b"0123456789abcdef0123456789abcdef" * 8)
        r_service.record_take(
            "local", remote_id, r_board["scenes"][0]["id"], "remote_tk_1",
            video=str(r_vid), latents={"latent": None, "prefix_frames": 0},
            seed=7, inputs=sb.scene_inputs(r_board, 0),
        )

        # Boot minimal in-process FastAPI server mirroring h3_workshop's owner cookie + routes
        prev_jobs_store = JOBS.store
        JOBS.store = r_store
        app = FastAPI()
        install_owner_cookie(app, r_store)
        install_project_transfer_routes(app, store=r_store, runtime_config=lambda: r_runtime)
        handlers = workshop_handlers(r_runtime, r_store)
        install_storyboard_page(app, handlers, gpu=False)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        try:
            deadline = time.time() + 10.0
            while not server.started and time.time() < deadline:
                time.sleep(0.05)
            self.assertTrue(server.started, "Test FastAPI server failed to start")
            base_url = f"http://127.0.0.1:{port}"

            # 1. list
            self.assertEqual(ss.main(["list", "--url", base_url]), 0)

            # 2. pull with --takes none (fast metadata + media pull!)
            self.assertEqual(
                ss.main([
                    "pull", "--url", base_url, "--project", "Breakwater Dawn",
                    "--workspace", str(local_ws), "--takes", "none",
                ]),
                0,
            )

            # 3. Local edit of Scene 3 prompt only
            l_store, _, l_service = ss._make_runtime(local_ws)
            local_id, _, l_board = ss._resolve_local_board(l_store, "Breakwater Dawn")
            self.assertEqual(local_id, remote_id)
            self.assertTrue(l_board["takes"]["remote_tk_1"].get("omitted"))
            l_service.update_scene(
                "local", local_id, l_board["scenes"][2]["id"],
                prompt=_valid_t2va_prompt().replace("64 BPM", "68 BPM"),
            )

            # 4. Push back with --takes none --verify (must validate, merge, preserve remote take, & HTTP verify!)
            self.assertEqual(
                ss.main([
                    "push", "--url", base_url, "--project", "Breakwater Dawn",
                    "--workspace", str(local_ws), "--takes", "none", "--verify",
                ]),
                0,
            )

            # Verify remote kept Scene 1's real take AND received Scene 3's prompt update!
            final_remote = r_service.load("local", remote_id)
            self.assertIn("68 BPM", final_remote["scenes"][2]["prompt"])
            self.assertFalse(final_remote["takes"]["remote_tk_1"].get("omitted"))
            self.assertTrue(Path(final_remote["takes"]["remote_tk_1"]["video"]).is_file())
        finally:
            server.should_exit = True
            thread.join(timeout=5.0)
            JOBS.store = prev_jobs_store

    def test_gen_images_parallel_gpt25_flare_sunburst_primary_failback_and_dag(self) -> None:
        """Verify gen-images defaults to GPT Image 2.5 flare+sunburst on primary+failback across DAG waves."""
        from h3_app.generation.results import GenerationUpdate
        from h3_app.gpt_image import GptImageCredentials

        spec = {
            "style_anchor": "ref_style",
            "reference_assets": {
                "ref_style": {"filename": "ref_style.png", "prompt": "Style frame: coastal watercolor."},
                "ref_char_a": {
                    "filename": "ref_char_a.png",
                    "input_images": ["ref_style"],
                    "prompt": "Image 1 style only. Character A single portrait.",
                },
                "ref_scene_a": {
                    "filename": "ref_scene_a.png",
                    "input_images": ["ref_style"],
                    "prompt": "Image 1 style only. Empty harbor room.",
                },
            },
            "clip_keyframes": {
                "kf_01": {
                    "filename": "kf_01.jpg",
                    "input_images": ["ref_char_a", "ref_scene_a"],
                    "prompt": "Image 1 char A in Image 2 room.",
                }
            },
        }
        spec_path = self.root / "img_proj" / "ref_assets_spec.json"
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        spec_path.write_text(json.dumps(spec), encoding="utf-8")

        recorded_calls: list[tuple[tuple[str, ...], tuple[str, ...], int]] = []
        call_lock = threading.Lock()

        def fake_gpt_gen(req, rt):
            out = rt.output_dir / f"gen_{len(recorded_calls)}.png"
            _make_png(out, (90, 110, 130), (1920, 1088))
            with call_lock:
                recorded_calls.append((tuple(req.models), tuple(req.endpoints or ()), len(req.reference_images)))
            yield GenerationUpdate([str(out)], "ok")

        fake_creds = GptImageCredentials(
            api_url="https://primary.example/openai/v1",
            api_key="pk",
            failback_url="https://failback.example/openai/v1",
            failback_key="fk",
        )
        with (
            patch("h3_app.gpt_image.gpt_image_credentials", return_value=fake_creds),
            patch("h3_app.generation.gpt_image.generate_gpt_image", side_effect=fake_gpt_gen),
        ):
            results = cm.generate_images_from_spec(spec_path, workers=4)

        self.assertEqual(len(results), 4)
        self.assertTrue(all(r["status"] == "generated" for r in results))
        # Verify BOTH primary and failback endpoints were enabled on every call!
        for models_used, eps_used, _ in recorded_calls:
            self.assertEqual(eps_used, ("primary", "failback"))
        # Wave 2 had 2 parallel assets -> must distribute across BOTH flare AND sunburst!
        all_models = {m for ms, _, _ in recorded_calls for m in ms}
        self.assertEqual(all_models, {"gpt-image-2.5-flare", "gpt-image-2.5-sunburst"})
        # Keyframe converted cleanly to requested .jpg suffix
        kf_path = spec_path.parent / "kf_01.jpg"
        self.assertTrue(kf_path.is_file())
        self.assertEqual(kf_path.read_bytes()[:2], b"\xff\xd8")

    def test_gen_images_rejects_review_only_design_sheet_input(self) -> None:
        spec = {
            "reference_assets": {
                "sheet_char": {
                    "filename": "sheet.png",
                    "asset_kind": "design_sheet",
                    "prompt": "Multi-view turnaround sheet.",
                },
                "kf_bad": {
                    "filename": "kf.png",
                    "input_images": ["sheet_char"],
                    "prompt": "Keyframe using sheet.",
                },
            }
        }
        spec_path = self.root / "bad_img" / "ref_assets_spec.json"
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "review-only"):
            cm.generate_images_from_spec(spec_path, dry_run=True)

    def test_gen_voices_remote_fallback_to_local_qwen_gpu(self) -> None:
        """Verify gen-voices tries MODAL_TTS_URL first and falls back to local Qwen3-TTS GPU on failure."""
        out_wav = self.root / "voices" / "s1.wav"
        sample_wav = _make_wav(self.root / "voices" / "src.wav")
        items = [
            {
                "id": "S1",
                "description": "35-year-old male, calm baritone. Clean dry studio speech, no music or noise.",
                "text": "The harbor bells ring at dawn.",
                "language": "English",
                "out_path": out_wav,
            }
        ]

        # Case 1: Remote fails -> automatic local Qwen VoiceDesign fallback + VRAM stop()
        stop_called = []
        with (
            patch.object(cm, "_call_remote_voice_design", side_effect=RuntimeError("503 service unavailable")),
            patch("h3_app.voice_design.generate_references", return_value=[(sample_wav, items[0]["text"], "")]) as mock_local,
            patch("h3_app.audio_tools.stop", side_effect=lambda: stop_called.append(True)),
        ):
            res = cm.generate_voices(items, backend="auto", voice_url="https://dead-endpoint.example/")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["backend"], "local_qwen_voice_design")
        self.assertTrue(out_wav.is_file())
        self.assertEqual(mock_local.call_count, 1)
        self.assertEqual(len(stop_called), 1)

        # Case 2: Remote succeeds -> uses remote, never touches local GPU
        out_wav_2 = self.root / "voices" / "s2.wav"
        items[0]["out_path"] = out_wav_2
        with (
            patch.object(cm, "_call_remote_voice_design", return_value=sample_wav.read_bytes()),
            patch("h3_app.voice_design.generate_references") as mock_local_2,
        ):
            res2 = cm.generate_voices(items, backend="auto", voice_url="https://ok-endpoint.example/")
        self.assertEqual(res2[0]["backend"], "remote_modal_tts")
        self.assertTrue(out_wav_2.is_file())
        mock_local_2.assert_not_called()

        # Case 3: MODAL_TTS_URL absent -> automatic local Qwen VoiceDesign fallback
        out_wav_3 = self.root / "voices" / "s3.wav"
        items[0]["out_path"] = out_wav_3
        with (
            patch.object(cm, "env_or_dotenv", side_effect=lambda k: "" if k == "MODAL_TTS_URL" else ""),
            patch("h3_app.voice_design.generate_references", return_value=[(sample_wav, items[0]["text"], "")]) as mock_local_3,
            patch("h3_app.audio_tools.stop"),
        ):
            res3 = cm.generate_voices(items, backend="auto", voice_url="")
        self.assertEqual(res3[0]["backend"], "local_qwen_voice_design")
        self.assertTrue(out_wav_3.is_file())
        self.assertEqual(mock_local_3.call_count, 1)

    def test_gen_images_nano_banana_fallback_and_multi_variant(self) -> None:
        from h3_app.generation.results import GenerationUpdate
        from h3_app.gpt_image import GptImageCredentials

        fake_creds = GptImageCredentials(
            api_url="https://primary.example/openai/v1",
            api_key="pk",
            failback_url="https://failback.example/openai/v1",
            failback_key="fk",
        )
        nb_calls = []

        def fake_nb(engine, model, res, count, prompt, refs, rt, **kw):
            nb_calls.append((engine, model, res, kw.get("aspect_ratio")))
            out = rt.output_dir / "nb.png"
            _make_png(out, (30, 160, 140), (1344, 756))
            yield GenerationUpdate([str(out)], "ok")

        out_path = self.root / "nb_fallback.png"
        with (
            patch("h3_app.gpt_image.gpt_image_credentials", return_value=fake_creds),
            patch("h3_app.generation.gpt_image.generate_gpt_image", side_effect=RuntimeError("safety refusal")),
            patch("h3_app.generation.hosted_image.generate_hosted_image", side_effect=fake_nb),
        ):
            res = cm.generate_one_image(
                "Dramatic coastal cliff",
                out_path,
                engine="gpt_image",
                fallback_engine="nano_banana",
            )
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["engine"], "nano_banana")
        self.assertEqual(nb_calls, [("nano_banana", "gemini-nano-banana-3", "2K", "16:9")])
        self.assertTrue(out_path.is_file())

    def test_dotenv_reads_voice_and_image_endpoint_keys(self) -> None:
        from h3_app.gpt_image import read_dotenv

        sample_env = self.root / ".env.sample"
        sample_env.write_text(
            "GPT_IMAGE_API_URL=https://primary.example/openai/v1\n"
            "GPT_IMAGE_API_KEY=dummy-primary\n"
            "GPT_IMAGE_API_FAILBACK_URL=https://failback.example/openai/v1\n"
            "GPT_IMAGE_API_FAILBACK_KEY=dummy-failback\n"
            "gemini_api_key=dummy-gemini\n"
            "MODAL_TTS_URL=https://voice.example/\n"
            "MODAL_TTS_TIMEOUT=3600\n",
            encoding="utf-8",
        )
        env = read_dotenv(sample_env)
        self.assertEqual(env["MODAL_TTS_URL"], "https://voice.example/")
        self.assertEqual(env["MODAL_TTS_TIMEOUT"], "3600")
        self.assertEqual(env["GPT_IMAGE_API_URL"], "https://primary.example/openai/v1")
        self.assertEqual(env["GPT_IMAGE_API_FAILBACK_URL"], "https://failback.example/openai/v1")
        self.assertEqual(env["GEMINI_API_KEY"], "dummy-gemini")

    def test_auto_enables_silent_acting_for_offscreen_only_vo_with_onstage_characters(self) -> None:
        spec_dir = self.root / "vo_spec"
        spec_dir.mkdir(parents=True, exist_ok=True)

        # 1. Ref2VA: off-screen-only VO while character is on stage -> auto ON
        vo_ref_prompt = _valid_ref2va_prompt().replace(
            "steps onto the landing and says, <d>[English] Watch the breakwater tide.</d> "
            "She closes her lips and sets the brass lantern gently onto the stone sill.",
            "stands silently on the landing gazing out to sea as she says in an off-screen voiceover, "
            "<d>[English] Watch the breakwater tide.</d> while <Subject 1>'s lips remain completely closed.",
        )
        # 2. Ref2VA: on-screen dialogue -> stays OFF
        onscreen_prompt = _valid_ref2va_prompt()
        # 3. Ref2VA: mixed (one off-screen VO + one on-screen line) -> stays OFF
        mixed_prompt = _valid_ref2va_prompt().replace(
            "steps onto the landing and says, <d>[English] Watch the breakwater tide.</d> "
            "She closes her lips and sets the brass lantern gently onto the stone sill.",
            "walks onto the landing as she says in an off-screen voiceover, "
            "<d>[English] The harbor never sleeps.</d> while <Subject 1>'s lips remain completely closed. "
            "Then <Subject 1> (S1), the weathered harbor keeper with a calm mezzo voice, turns and says, "
            "<d>[English] Watch the tide.</d> She closes her lips.",
        )
        # 4. T2VA: pure empty landscape B-roll with off-screen narrator (no on-stage characters) -> stays OFF
        broll_vo_prompt = (
            "integrated_multimodal_description: [Shot 1] Wide exterior shot at dawn over a rocky northern breakwater. "
            "An elderly lighthouse keeper (S1) with a weathered baritone says in an off-screen voiceover, "
            "<d>[English] She walked away from the harbor before sunrise.</d> "
            "White foam curls slowly across empty dark granite blocks.\n\n"
            "overall_soundscape: Deep rhythmic ocean surf rolling over wet rock.\n\n"
            "non_diegetic_music: N/A\n"
        )
        # 5. Ref2VA: off-screen-only VO with explicit silent_acting: false override -> stays OFF (and validate warns)
        spec = {
            "name": "Silent Acting Auto Test",
            "settings": {"width": 1280, "height": 736},
            "cast": [{"name": "Mara", "image": str(self.mara_png)}],
            "scenes": [
                {
                    "key": "vo_auto",
                    "title": "Off-screen VO on stage",
                    "prompt": vo_ref_prompt,
                    "seconds": 6,
                    "link": "cut",
                    "mode": "Reference media",
                    "cast": ["Mara"],
                    "ref_images": [str(self.hall_png)],
                    "ref_audios": [str(self.voice_wav)],
                },
                {
                    "key": "onscreen",
                    "title": "On-screen dialogue",
                    "prompt": onscreen_prompt,
                    "seconds": 6,
                    "link": "cut",
                    "mode": "Reference media",
                    "cast": ["Mara"],
                    "ref_images": [str(self.hall_png)],
                    "ref_audios": [str(self.voice_wav)],
                },
                {
                    "key": "mixed",
                    "title": "Mixed VO and on-screen",
                    "prompt": mixed_prompt,
                    "seconds": 8,
                    "link": "cut",
                    "mode": "Reference media",
                    "cast": ["Mara"],
                    "ref_images": [str(self.hall_png)],
                    "ref_audios": [str(self.voice_wav)],
                },
                {
                    "key": "broll_vo",
                    "title": "Empty landscape VO",
                    "prompt": broll_vo_prompt,
                    "seconds": 6,
                    "link": "cut",
                    "mode": "Text to video",
                },
                {
                    "key": "vo_override_off",
                    "title": "Explicit off override",
                    "prompt": vo_ref_prompt,
                    "seconds": 6,
                    "link": "cut",
                    "mode": "Reference media",
                    "cast": ["Mara"],
                    "ref_images": [str(self.hall_png)],
                    "ref_audios": [str(self.voice_wav)],
                    "silent_acting": False,
                },
            ],
        }
        spec_path = spec_dir / "spec.json"
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

        self.assertEqual(
            ss.main(["import-spec", "--workspace", str(self.ws), "--spec", str(spec_path)]),
            0,
        )
        store, _runtime, _service = ss._make_runtime(self.ws)
        _bid, _bname, board = ss._resolve_local_board(store, "Silent Acting Auto Test")
        by_key = {sc["key"]: sc for sc in board["scenes"]}

        self.assertTrue(by_key["vo_auto"]["silent_acting"])
        self.assertEqual(by_key["vo_auto"]["silent_acting_strength"], 0.5)
        self.assertFalse(by_key["onscreen"]["silent_acting"])
        self.assertFalse(by_key["mixed"]["silent_acting"])
        self.assertFalse(by_key["broll_vo"]["silent_acting"])
        self.assertFalse(by_key["vo_override_off"]["silent_acting"])

        # validate warns on vo_override_off (off-screen VO on stage with silent_acting off)
        # and does NOT warn about silent_acting on vo_auto.
        _, _, errors, warnings = ss._validate_storyboard(self.ws, "Silent Acting Auto Test")
        self.assertEqual(errors, [])
        self.assertTrue(any("Scene 5" in w and "silent_acting" in w for w in warnings), warnings)
        self.assertFalse(any("Scene 1" in w and "silent_acting" in w for w in warnings), warnings)

        # export-spec preserves silent_acting & silent_acting_strength
        export_dir = self.root / "vo_export"
        self.assertEqual(
            ss.main([
                "export-spec",
                "--workspace", str(self.ws),
                "--project", "Silent Acting Auto Test",
                "--out", str(export_dir),
            ]),
            0,
        )
        exported = json.loads((export_dir / "spec.json").read_text(encoding="utf-8"))
        exp_by_key = {sc["key"]: sc for sc in exported["scenes"]}
        self.assertTrue(exp_by_key["vo_auto"]["silent_acting"])
        self.assertEqual(exp_by_key["vo_auto"]["silent_acting_strength"], 0.5)
        self.assertNotIn("silent_acting", exp_by_key["onscreen"])

    def test_unified_local_storage_matches_studio_and_workshop(self) -> None:
        from h3_app.config import RuntimeConfig
        from h3_app.virtual_hosts.paths import default_virtual_hosts_root
        from h3_app.workspace_store import default_store

        ss_skill_scripts = _REPO_ROOT / ".agents" / "skills" / "soundstage-workshop" / "scripts"
        if str(ss_skill_scripts) not in sys.path:
            sys.path.insert(0, str(ss_skill_scripts))
        import workshop_sync as ws_cli

        fake_h3 = self.root / "fake_h3"
        env = {
            "COMFY_DIR": str(fake_h3 / "ComfyUI"),
            "GRADIO_OUTPUT_DIR": str(fake_h3 / "gradio_outputs"),
            "H3_WORKSPACE_DIR": "",
        }
        with patch.dict(os.environ, env, clear=False):
            studio_rt = RuntimeConfig.from_environment(_REPO_ROOT)
            studio_store = default_store(studio_rt.outputs_dir)
            studio_vh = default_virtual_hosts_root(studio_rt)

            for alias in ("", "local", _REPO_ROOT, _REPO_ROOT / "h3"):
                sb_store, sb_rt, _ = ss._make_runtime(alias)
                ss_store, ss_rt = ws_cli._make_runtime(alias)

                self.assertEqual(sb_rt.outputs_dir, studio_rt.outputs_dir)
                self.assertEqual(sb_rt.output_dir, studio_rt.output_dir)
                self.assertEqual(sb_rt.input_dir, studio_rt.input_dir)
                self.assertEqual(sb_store.database, studio_store.database)
                self.assertEqual(default_virtual_hosts_root(sb_rt), studio_vh)

                self.assertEqual(ss_rt.outputs_dir, studio_rt.outputs_dir)
                self.assertEqual(ss_rt.output_dir, studio_rt.output_dir)
                self.assertEqual(ss_rt.input_dir, studio_rt.input_dir)
                self.assertEqual(ss_store.database, studio_store.database)
                self.assertEqual(default_virtual_hosts_root(ss_rt), studio_vh)

            # Explicit isolated workspace directory remains isolated
            iso = self.root / "isolated_ws"
            iso_sb_store, iso_sb_rt, _ = ss._make_runtime(iso)
            iso_ss_store, iso_ss_rt = ws_cli._make_runtime(iso)
            self.assertEqual(iso_sb_rt.outputs_dir, (iso / "outputs").resolve())
            self.assertEqual(iso_sb_store.database, (iso / "state" / "workspace.sqlite3").resolve())
            self.assertEqual(iso_ss_rt.outputs_dir, (iso / "outputs").resolve())
            self.assertEqual(iso_ss_store.database, (iso / "state" / "workspace.sqlite3").resolve())

    def test_shared_validation_json_and_outdated_reasons(self) -> None:
        from contextlib import redirect_stdout
        import io
        from h3_app import storyboard as sb

        store, runtime, service = ss._make_runtime(self.root)
        board_id = service.create("owner", "Validation Board", sb.make_profile(sb.request_defaults(), sb.request_defaults()))
        service.sync("owner", board_id, [
            {"key": "s1", "title": "One", "prompt": "Uses <Picture 4> with no pics", "seconds": 6, "link": sb.CUT, "mode": sb.TEXT, "cast": []},
        ], cast=[])
        board = service.load("owner", board_id)
        report = sb.validate_board(board, allow_draft_prompts=True, check_files=False)
        self.assertFalse(report["ok"])
        codes = {d["code"] for d in report["diagnostics"]}
        self.assertIn("REFERENCE_SLOT_MISSING", codes)

        # CLI validate --json outputs the same structured diagnostic
        buf = io.StringIO()
        with redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                ss.main(["validate", "--workspace", str(self.root), "--project", board_id, "--allow-draft-prompts", "--json"])
        self.assertEqual(ctx.exception.code, 1)
        parsed = json.loads(buf.getvalue())
        self.assertFalse(parsed["ok"])
        self.assertIn("REFERENCE_SLOT_MISSING", {d["code"] for d in parsed["diagnostics"]})

        # Outdated reasons explain prompt & duration drift
        board["takes"]["t1"] = {
            "id": "t1",
            "video": str(self.root / "v1.mp4"),
            "inputs": {**sb.scene_inputs(board, 0), "prompt": "Different prompt", "seconds": 8},
        }
        board["scenes"][0]["takes"] = ["t1"]
        board["scenes"][0]["in_use"] = "t1"
        reasons = sb.outdated_reasons(board, 0)
        self.assertTrue(any("Prompt" in r for r in reasons))
        self.assertTrue(any("Duration" in r for r in reasons))

    def test_continuity_audit_splits_across_missing_takes(self) -> None:
        from contextlib import redirect_stdout
        import io
        from h3_app import storyboard as sb

        store, runtime, service = ss._make_runtime(self.root)
        board_id = service.create("owner", "Continuity Gap", sb.make_profile(sb.request_defaults(), sb.request_defaults()))
        service.sync("owner", board_id, [
            {"key": "s1", "title": "One", "prompt": "First", "seconds": 5, "link": sb.CUT, "mode": sb.TEXT, "cast": []},
            {"key": "s2", "title": "Two", "prompt": "Second", "seconds": 5, "link": sb.FLOW, "mode": sb.TEXT, "cast": []},
            {"key": "s3", "title": "Three", "prompt": "Third", "seconds": 5, "link": sb.CUT, "mode": sb.TEXT, "cast": []},
        ], cast=[])
        v1 = self.root / "v1.mp4"
        v3 = self.root / "v3.mp4"
        v1.write_bytes(b"fake1")
        v3.write_bytes(b"fake3")

        def attach(board):
            board["takes"]["t1"] = {"id": "t1", "video": str(v1), "inputs": sb.scene_inputs(board, 0)}
            board["scenes"][0]["takes"] = ["t1"]
            board["scenes"][0]["in_use"] = "t1"
            board["takes"]["t3"] = {"id": "t3", "video": str(v3), "inputs": sb.scene_inputs(board, 2)}
            board["scenes"][2]["takes"] = ["t3"]
            board["scenes"][2]["in_use"] = "t3"

        service.change("owner", board_id, attach)
        buf = io.StringIO()
        with patch("h3_app.take_review.audit_storyboard_continuity") as mock_audit, redirect_stdout(buf):
            rc = ss.main(["review", "--workspace", str(self.root), "--project", board_id, "--action", "continuity"])
        self.assertEqual(rc, 0)
        mock_audit.assert_not_called()
        report = json.loads(buf.getvalue())
        self.assertEqual(report["pairs"], [])
        self.assertEqual(len(report["unverified_boundaries"]), 2)
        self.assertEqual(
            [(b["from_scene"], b["to_scene"]) for b in report["unverified_boundaries"]],
            [(1, 2), (2, 3)],
        )


if __name__ == "__main__":
    unittest.main()
