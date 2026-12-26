"""SGLang-Omni Drama 3 route: environment, server lifecycle, chunking, checks and joining."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from h3_app.drama3.serving import audio, environment, generate, server
from h3_app.drama3.serving.generate import frame_budget
from h3_app.drama3.serving.planner import CHUNK_BYTES, expected_seconds, parse_turns, plan_chunks, spoken_text
from h3_app.errors import H3Error
from h3_app.workers import env as worker_env
from h3_app.generation.drama3 import validate_drama3 as validate_request
from h3_app.generation.requests import Drama3Request
from h3_requirements import drama3_sglang_install_commands

RATE = 44100


def tone(seconds, rate=RATE, silent_tail=0.0):
    t = np.arange(int(seconds * rate)) / rate
    voiced = 0.3 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    return np.concatenate([voiced, np.zeros(int(silent_tail * rate), dtype=np.float32)])


def float_wav(samples, rate=RATE):
    payload = samples.astype("<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    return (b"RIFF" + struct.pack("<I", 36 + len(payload)) + b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt
            + b"data" + struct.pack("<I", len(payload)) + payload)


class PlannerTests(unittest.TestCase):
    def test_turns_merge_consecutive_lines_of_one_speaker(self):
        script = "Intro line.\n<|speaker:1|> Hi there.\n<|speaker:1|> Still me.\n<|speaker:0|> Back to zero."
        self.assertEqual(parse_turns(script),
                         [("Speaker 0", "Intro line."), ("Speaker 1", "Hi there."), ("Speaker 1", "Still me."),
                          ("Speaker 0", "Back to zero.")])
        chunks = plan_chunks(script)
        self.assertEqual([(c.speaker, c.text) for c in chunks],
                         [("Speaker 0", "Intro line."), ("Speaker 1", "Hi there. Still me."),
                          ("Speaker 0", "Back to zero.")])
        self.assertEqual([c.index for c in chunks], [0, 1, 2])
    def test_merged_chunks_remember_their_script_lines(self):
        script = ("<|speaker:1|> Hi there.\n<|speaker:1|> Still me, and\n<|speaker:1|> still talking.\n"
                  "<|speaker:0|> 你好。\n<|speaker:0|> 再见。")
        chunks = plan_chunks(script)
        self.assertEqual(chunks[0].text, "Hi there. Still me, and still talking.")
        self.assertEqual(chunks[0].lines, ("Hi there.", "Still me, and", "still talking."))
        self.assertEqual((chunks[1].text, chunks[1].lines), ("你好。再见。", ("你好。", "再见。")))
        split = plan_chunks("<|speaker:0|> " + " ".join(f"Sentence number {n} is here." for n in range(30)))
        self.assertGreater(len(split), 1)
        self.assertTrue(all(chunk.lines == (chunk.text,) for chunk in split))
    def test_long_turns_split_at_sentence_ends_without_breaking_cues(self):
        sentence = "This sentence has [softly, almost to herself. Then louder] a cue with a period inside."
        chunks = plan_chunks("<|speaker:2|> " + " ".join([sentence] * 8), limit=200)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(chunk.speaker, "Speaker 2")
            self.assertEqual(chunk.text.count("["), chunk.text.count("]"))
            self.assertLessEqual(len(chunk.text.encode()), 200 + len(sentence))
    def test_cjk_turns_split_without_spaces_and_stay_under_the_server_budget(self):
        paragraph = ("今天的 AI 基础设施热潮，得益于当今顶尖科技公司空前惊人的利润。正如塞姆巴莱斯特所解释的，"
                     "这些公司的盈利能力如此之强。“它们正在产生前所未有的自由现金流，”塞姆巴莱斯特告诉我。"
                     "“它们赚得盆满钵满，这就是为什么它们有能力每年投入数千亿美元的资本支出。”") * 3
        chunks = plan_chunks("<|speaker:0|> " + paragraph)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(c.text for c in chunks), paragraph.replace("。 ", "。"))
        for chunk in chunks:
            self.assertFalse(chunk.text.startswith("”"))
            self.assertLessEqual(len(chunk.text.encode()), CHUNK_BYTES * 2)
            self.assertLessEqual(frame_budget(chunk.text, 8192), 2048)
        self.assertEqual(frame_budget("字" * 2000, 8192), 2048)
    def test_a_split_turn_carries_its_delivery_cue_into_the_next_request(self):
        body = " ".join(["The corridor stretched on, [tense, low] cold and narrow. [sighs]"]
                        + [f"Door number {n} was shut, and no light came from under it." for n in range(12)])
        chunks = plan_chunks("<|speaker:0|> " + body + "\n<|speaker:0|> Then, [hushed] a sound.")
        self.assertGreater(len(chunks), 2)
        self.assertEqual(chunks[0].text.count("[tense, low]"), 1)
        # A later request starts fresh, so it repeats the turn's last delivery cue (never an audible event).
        self.assertTrue(chunks[1].text.startswith("Door number "))
        self.assertIn(", [tense, low] and no light", chunks[1].text)
        self.assertNotIn("[sighs]", chunks[1].text)
        self.assertTrue(chunks[1].lines[0].startswith(chunks[1].text.split(" Door")[0]))
        # A request whose own cue comes later still opens with the carried one, so its first
        # sentence does not fall back to the voice's neutral read; its own cue takes over after.
        last = chunks[-1].text
        self.assertIn("[hushed]", last)
        if not last.startswith("Then"):
            self.assertEqual(last.count("[tense, low]"), 1)
            self.assertLess(last.index("[tense, low]"), last.index("[hushed]"))
        self.assertEqual(plan_chunks("<|speaker:0|> " + body + " Then, [hushed] a sound.")[-1].text.count("[hushed]"),
                         1)
        # The lines a request speaks are still cut where the script's lines meet.
        self.assertEqual(chunks[-1].lines[-1], "Then, [hushed] a sound.")
        self.assertEqual(plan_chunks("<|speaker:0|> Plain line.")[0].text, "Plain line.")

    def test_spoken_text_and_expected_length(self):
        self.assertEqual(spoken_text("<|speaker:0|> I got [laughing] <emphasis>the job</emphasis>."), "I got the job .")
        self.assertAlmostEqual(expected_seconds("one two three four five [sighs]"), 2.5)
        self.assertAlmostEqual(expected_seconds("等我一下咱们继续看这只包"), 12 / 4.5)
        self.assertAlmostEqual(expected_seconds("喂{wei4}。[small laugh]喂{wei4}，不要，等下"), 6 / 4.5 + 0.5)


class AudioTests(unittest.TestCase):
    def test_decodes_float_and_pcm16_wav(self):
        samples = tone(0.5)
        decoded, rate = audio.decode_wav(float_wav(samples))
        self.assertEqual(rate, RATE)
        np.testing.assert_allclose(decoded, samples, atol=1e-6)
        pcm, rate = audio.decode_wav(audio.encode_wav(samples, RATE))
        np.testing.assert_allclose(pcm, samples, atol=1e-4)
        with self.assertRaises(ValueError):
            audio.decode_wav(b"not a wav")

    def test_saved_mp3_is_constant_bitrate_so_subtitle_clicks_seek_exactly(self):
        # LAME tags a constant-bitrate MP3 "Info" and a variable one "Xing"; browsers seek only the former exactly.
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "speech.mp3"
            audio.save_mp3(np.concatenate([tone(1.0), np.zeros(RATE, dtype=np.float32), tone(1.0)]), RATE, target)
            head = target.read_bytes()[:4096]
        self.assertIn(b"Info", head)
        self.assertNotIn(b"Xing", head)

    def test_take_checks(self):
        self.assertTrue(audio.check_take(tone(4.0), RATE, 4.0).ok)
        self.assertEqual(audio.check_take(np.zeros(RATE * 10, np.float32), RATE, 4.0).reason, "no speech")
        self.assertIn("too short", audio.check_take(tone(1.0, silent_tail=9.0), RATE, 10.0).reason)
        self.assertIn("runs on", audio.check_take(tone(30.0), RATE, 4.0).reason)
        # Clear failures: most of a long line skipped, or a take the length cap stopped.
        skipped = audio.check_take(tone(1.0), RATE, 10.0)
        self.assertFalse(skipped.ok)
        self.assertIn("far too short", skipped.reason)
        self.assertTrue(audio.check_take(tone(0.4), RATE, 2.0).ok)  # short lines are only estimates
        capped = audio.check_take(tone(12.0), RATE, 4.0, max_seconds=12.0)
        self.assertFalse(capped.ok)
        self.assertIn("length cap", capped.reason)
    def test_quiet_short_speech_and_edge_padding_are_not_failures(self):
        quiet = tone(0.12) * 0.001
        padded = np.concatenate([np.zeros(2 * RATE), quiet, np.zeros(3 * RATE)]).astype(np.float32)
        check = audio.check_take(padded, RATE, 0.8)
        self.assertTrue(check.ok)
        self.assertFalse(check.warnings)
        self.assertGreater(len(audio.tidy_take(padded, RATE)), 0)
    def test_duration_and_internal_pause_heuristics_are_advisory(self):
        for samples, expected, warning in (
            (tone(2.2), 10.0, "too short"),
            (tone(30.0), 4.0, "runs on"),
            (np.concatenate([tone(1.0), np.zeros(5 * RATE), tone(1.0)]), 2.0, "internal pauses"),
        ):
            with self.subTest(warning=warning):
                check = audio.check_take(samples, RATE, expected)
                self.assertTrue(check.ok)
                self.assertIn(warning, " ".join(check.warnings))
    def test_invalid_audio_is_not_scored_as_a_good_take(self):
        for samples, rate in ((tone(1.0), 0), (np.array([np.nan], dtype=np.float32), RATE)):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                audio.check_take(samples, rate, 1.0)
    def test_tidy_trims_edges_and_shortens_long_silences(self):
        take = np.concatenate([np.zeros(RATE), tone(1.0), np.zeros(4 * RATE), tone(1.0), np.zeros(RATE)])
        tidied = audio.tidy_take(take.astype(np.float32), RATE)
        self.assertLess(len(tidied) / RATE, 2.0 + audio.KEPT_GAP + 2 * audio.EDGE_PAD_SECONDS + 0.1)
        self.assertGreater(len(tidied) / RATE, 2.0)
    def test_join_uses_turn_and_same_speaker_gaps(self):
        joined = audio.join_takes([(0, tone(1.0)), (0, tone(1.0)), (1, tone(1.0))], RATE)
        expected = 3.0 + audio.SAME_SPEAKER_GAP + audio.TURN_GAP
        self.assertAlmostEqual(len(joined) / RATE, expected, places=2)
    def test_lines_are_cut_at_the_pauses_nearest_their_estimate(self):
        gap = np.zeros(int(0.3 * RATE), dtype=np.float32)
        breath = np.zeros(int(0.06 * RATE), dtype=np.float32)
        # A breath inside the first line must not be taken for the end of a line.
        take = np.concatenate([tone(1.0), breath, tone(1.0), gap, tone(0.5), gap, tone(2.0)])
        bounds = audio.line_bounds(take, RATE, [2.0, 0.5, 2.0])
        first_gap = int(2.06 * RATE)
        self.assertEqual(len(bounds), 3)
        self.assertEqual(bounds[0][0], 0)
        self.assertEqual(bounds[-1][1], len(take))
        self.assertAlmostEqual(bounds[0][1] / RATE, first_gap / RATE, delta=0.03)
        self.assertAlmostEqual(bounds[1][0] / RATE, (first_gap + len(gap)) / RATE, delta=0.03)
        self.assertAlmostEqual(bounds[2][0] / RATE, 3.16, delta=0.03)
        # Without pauses the estimate alone places the cut.
        self.assertEqual(audio.line_bounds(tone(3.0), RATE, [1.0, 2.0]), [(0, RATE), (RATE, 3 * RATE)])
        self.assertEqual(audio.line_bounds(tone(1.0), RATE, [1.0]), [(0, RATE)])
    def test_join_reports_where_each_take_lands(self):
        spans = []
        joined = audio.join_takes([(0, tone(1.0)), (0, tone(0.5)), (1, tone(1.0))], RATE, spans)
        same, turn = int(RATE * audio.SAME_SPEAKER_GAP), int(RATE * audio.TURN_GAP)
        self.assertEqual(spans, [(0, RATE), (RATE + same, RATE + same + RATE // 2),
                                 (RATE + same + RATE // 2 + turn, len(joined))])


class EnvironmentTests(unittest.TestCase):
    def test_uv_runs_as_a_module_when_no_executable_is_on_path(self):
        with patch.object(worker_env.shutil, "which", return_value=None), \
                patch("importlib.util.find_spec", return_value=object()):
            uv = environment.uv_command()
        self.assertEqual(uv[1:], ["-m", "uv"])
        commands = drama3_sglang_install_commands(PurePosixPath("/v"), uv)
        self.assertEqual(commands[0][:4], [uv[0], "-m", "uv", "venv"])
        self.assertEqual(commands[2][:4], [uv[0], "-m", "uv", "pip"])
        with patch.object(worker_env.shutil, "which", return_value=None), \
                patch("importlib.util.find_spec", return_value=None):
            self.assertIsNone(environment.uv_command())
    def test_sglang_install_pins_the_revision_with_fishaudio_extras(self):
        commands = drama3_sglang_install_commands(PurePosixPath("/opt/h3/sglang-omni-venv"))
        self.assertIn("protobuf>=6.33.5,<7.0.0", commands[1][-1])
        self.assertEqual(commands[2][commands[2].index("--overrides") + 1], "/opt/h3/sglang-omni-venv/h3-overrides.txt")
        self.assertIn("--prerelease=allow", commands[2])
        self.assertIn("--compile-bytecode", commands[2])
        self.assertIn("--torch-backend=cu130", commands[2])
        self.assertTrue(commands[2][-1].startswith("sglang-omni[fishaudio] @ git+https://github.com/sgl-project/sglang-omni.git@178efb5c"))
        self.assertEqual(environment.default_venv(Path("/app")), Path("/app/h3/sglang-omni-venv"))
    def test_readiness_requires_the_current_fingerprint(self):
        with tempfile.TemporaryDirectory() as root:
            venv = Path(root) / "venv"
            (venv / "bin").mkdir(parents=True)
            (venv / "bin" / "python").write_text("")
            self.assertFalse(environment.is_ready(venv))
            (venv / environment.READY_MARKER).write_text("stale")
            self.assertFalse(environment.is_ready(venv))
            (venv / environment.READY_MARKER).write_text(environment.fingerprint())
            self.assertTrue(environment.is_ready(venv))
    def test_install_env_scrubs_inherited_python_settings(self):
        with patch.dict("os.environ", {"PYTHONPATH": "/comfy", "VIRTUAL_ENV": "/main"}):
            env = environment.install_env(Path("/venv"))
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("VIRTUAL_ENV", env)
        self.assertEqual(env["PYTHONNOUSERSITE"], "1")
    def test_prepare_refuses_non_linux(self):
        with patch.object(environment.os, "name", "nt"), self.assertRaisesRegex(H3Error, "requires Linux"):
            environment.prepare(Path("venv"))


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.settings = server.ServerSettings(venv=root / "venv", data_dir=root / "data", model_root=root / "models")
        no_gpu_query = patch.object(server, "gpu_memory", return_value=None)  # never call the real nvidia-smi
        no_gpu_query.start()
        self.addCleanup(no_gpu_query.stop)

    def settings_for(self, **changes):
        return server.ServerSettings(**{**self.settings.__dict__, **changes})

    def test_speech_requests_share_one_pooled_session(self):
        instance = server.SglangOmniServer(self.settings_for(max_seqs=12))
        session = instance.http()
        self.assertIs(instance.http(), session)
        self.assertEqual(session.get_adapter("http://127.0.0.1:8096").poolmanager.connection_pool_kw["maxsize"], 12)
        with patch.object(session, "post", return_value=MagicMock(ok=True, content=b"wav")) as post:
            self.assertEqual(instance.speech({}), b"wav")
            self.assertEqual(instance.speech({}), b"wav")
        self.assertEqual(post.call_count, 2)
        instance.stop()
        self.assertIsNot(instance.http(), session)  # a stopped server drops its pooled connections

    def test_speech_trace_records_exact_target_reference_and_returned_audio(self):
        instance = server.SglangOmniServer(self.settings)
        text = "穿过树叶，一边走一边蹦跳着他们的小靴子"
        original = "Slicing through leaves and bouncing their booties as they go"
        payload = instance.payload(text=text, reference=Path(self.temp.name) / "reference.wav",
                                   transcript=original, max_new_tokens=256,
                                   sampling={"temperature": 1, "top_p": .9, "top_k": 0})
        response = MagicMock(ok=True, content=b"generated-wav")
        with patch.object(instance.http(), "post", return_value=response) as post, \
                patch.object(instance, "log_line") as log:
            self.assertEqual(instance.speech(payload), b"generated-wav")
        self.assertEqual(post.call_args.kwargs["json"]["input"], text)
        self.assertEqual(post.call_args.kwargs["json"]["references"][0]["text"], original)
        self.assertIn(text, log.call_args_list[0].args[0])
        self.assertIn(original, log.call_args_list[0].args[0])
        self.assertIn("sha256=", log.call_args_list[1].args[0])

    def test_speech_trace_io_failures_do_not_prevent_or_discard_audio(self):
        instance = server.SglangOmniServer(self.settings)
        for position in (0, 1):
            for error in (OSError("log disk full"), ValueError("log stream closed")):
                with self.subTest(position=position, error=error):
                    failures = [None, None]
                    failures[position] = error
                    with patch.object(instance.http(), "post", return_value=MagicMock(ok=True, content=b"valid-wav")) as post, \
                            patch.object(instance, "log_line", side_effect=failures):
                        self.assertEqual(instance.speech({"input": "Target dialogue"}), b"valid-wav")
                    self.assertEqual(post.call_count, 1)
                    self.assertEqual(instance._active_requests, 0)
                    self.assertFalse(instance._uncertain_request)
        with patch.object(instance.http(), "post", return_value=MagicMock(ok=False, status_code=400, text="bad input")), \
                patch.object(instance, "log_line", side_effect=OSError("log disk full")):
            with self.assertRaisesRegex(server.SpeechRequestError, "HTTP 400"):
                instance.speech({"input": "Target dialogue"})

    def test_sglang_environment_overrides_and_defaults(self):
        runtime = SimpleNamespace(script_dir=Path("/app"), comfy_dir=Path("/app/ComfyUI"))
        with patch.dict("os.environ", {}, clear=True):
            defaults = server.ServerSettings.from_environment(runtime)
        self.assertEqual(defaults.port, 8096)
        self.assertEqual(defaults.sleep_mode, "auto")
        with patch.dict("os.environ", {"H3_DRAMA3_SGLANG_SLEEP": "off"}):
            self.assertEqual(server.ServerSettings.from_environment(runtime).sleep_mode, "off")
        with self.assertRaisesRegex(ValueError, "auto or off"):
            self.settings_for(sleep_mode="invalid")
        self.assertEqual(defaults.data_dir, Path("/app/drama3-serving"))
        self.assertEqual(defaults.model_root, Path("/app/ComfyUI/models/drama3_serving"))
        with patch.dict("os.environ", {"H3_DRAMA3_SGLANG_DATA": "/data/d3",
                                       "H3_DRAMA3_SGLANG_ENGINE_MEMORY": "0.6",
                                       "H3_DRAMA3_SGLANG_CODEC_MEMORY": "0.1",
                                       "H3_DRAMA3_SGLANG_MAX_SEQS": "8",
                                       "H3_DRAMA3_SGLANG_PORT": "9000",
                                       "H3_DRAMA3_IMAGE_ROOM_GIB": "40"}, clear=True):
            custom = server.ServerSettings.from_environment(runtime)
        self.assertEqual((defaults.image_room_gib, custom.image_room_gib), (48.0, 40.0))
        self.assertEqual(custom.data_dir, Path("/data/d3"))
        self.assertEqual((custom.engine_memory, custom.codec_memory, custom.max_seqs, custom.port),
                         (0.6, 0.1, 8, 9000))

    def test_int4_checkpoint_has_its_own_pin_and_a_smaller_engine_share(self):
        runtime = SimpleNamespace(script_dir=Path("/app"), comfy_dir=Path("/app/ComfyUI"))
        with patch.dict("os.environ", {"H3_DRAMA3_SGLANG_CHECKPOINT": "INT4"}, clear=True):
            int4 = server.ServerSettings.from_environment(runtime)
        fp8 = self.settings_for(checkpoint="fp8")
        self.assertEqual(int4.checkpoint, "int4")
        self.assertIsNone(int4.engine_memory)
        self.assertEqual(int4.model_dir.name, "fishaudio--drama-3-int4--a6f588691a13")
        self.assertEqual(self.settings.model_dir.name, "dangvansam--drama-3-nvfp4--386b159c3aae")
        self.assertEqual(fp8.model_dir.name, "fishaudio--drama-3--78e5ab79e49a")
        rtx_pro_6000 = 97887  # MiB, as nvidia-smi reports it
        self.assertEqual(self.settings.engine_fraction(rtx_pro_6000), 0.375)  # (23.8 + 12) / 95.59 GiB
        self.assertEqual(self.settings.engine_fraction(None), 0.374)  # (23.8 + 12) / 95.6 GiB
        self.assertEqual(fp8.engine_fraction(rtx_pro_6000), 0.513)  # (37 + 12) / 95.6 GiB
        self.assertEqual(int4.engine_fraction(rtx_pro_6000), 0.343)  # (20.8 + 12) / 95.6 GiB
        self.assertEqual(int4.engine_fraction(None), 0.343)
        self.assertEqual(self.settings_for(engine_memory=0.6).engine_fraction(rtx_pro_6000), 0.6)
        self.assertEqual(self.settings.engine_fraction(24 * 1024), 0.9)  # never the whole GPU
        with self.assertRaisesRegex(ValueError, "nvfp4, fp8, int4"):
            self.settings_for(checkpoint="bf16")

    def test_free_vram_check_uses_the_checkpoint_engine_share(self):
        progress = MagicMock()
        with patch.object(server, "gpu_memory", return_value=(45 * 1024, 97887, "")):
            # NVFP4 (~43.4 GiB) and INT4 (~40.4 GiB) fit in 45 GiB; FP8's 56.7 GiB do not.
            server.SglangOmniServer(self.settings).check_free_vram(progress, evict=False)
            server.SglangOmniServer(self.settings_for(checkpoint="int4")).check_free_vram(progress, evict=False)
            with self.assertRaisesRegex(H3Error, "needs about 56.7 GiB"):
                server.SglangOmniServer(self.settings_for(checkpoint="fp8")).check_free_vram(progress, evict=False)

    def test_existing_pinned_checkpoint_is_reused_after_storage_rename(self):
        settings = self.settings_for(model_root=Path(self.temp.name) / "models" / "serving")
        target = settings.model_dir
        previous = settings.model_root.parent / "earlier-serving" / target.name
        previous.mkdir(parents=True)
        marker = previous / ".h3-complete"
        marker.write_text("stale", encoding="utf-8")
        self.assertEqual(settings.model_dir, target)
        marker.write_text(settings.pin.revision, encoding="utf-8")
        self.assertEqual(settings.model_dir, previous)
        self.assertEqual(server.ensure_model(settings), previous)

    def test_existing_sglang_kernel_cache_is_reused(self):
        previous = self.settings.data_dir.parent / "earlier-serving" / "sglang"
        (previous / "cache").mkdir(parents=True)
        self.assertEqual(self.settings.runtime_dir, previous)
        (self.settings.data_dir / "cache").mkdir(parents=True)
        self.assertEqual(self.settings.runtime_dir, self.settings.data_dir)

    def test_single_server_is_reused_and_replaced_when_settings_change(self):
        with patch.object(server, "_SERVER", None):
            first = server.shared_server(self.settings)
            self.assertIs(server.shared_server(self.settings), first)
            with patch.object(first, "stop") as stop:
                second = server.shared_server(self.settings_for(port=9000))
                stop.assert_called_once()
            self.assertIsNot(first, second)
            with patch.object(second, "release") as release:
                server.release_all()
                release.assert_called_once()

    def test_compile_and_jit_caches_live_with_the_persistent_data(self):
        with patch.dict("os.environ", {"H3_GPU_PROFILE": "default"}, clear=False):
            env = server.SglangOmniServer(self.settings).server_env()
        cache = self.settings.runtime_dir / "cache"
        for key, folder in (("FLASHINFER_WORKSPACE_BASE", "flashinfer"), ("XDG_CACHE_HOME", "xdg"),
                            ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"), ("TRITON_CACHE_DIR", "triton"),
                            ("CUDA_CACHE_PATH", "cuda")):
            self.assertEqual(env[key], str(cache / folder))
        self.assertEqual(env["CUDA_CACHE_MAXSIZE"], server.CUDA_CACHE_MAXSIZE_BYTES)

        with patch.dict("os.environ", {"H3_GPU_PROFILE": "b300"}, clear=False):
            b300_env = server.SglangOmniServer(self.settings).server_env()
        b300_cache = cache / "b300"
        self.assertEqual(b300_env["TRITON_CACHE_DIR"], str(b300_cache / "triton"))
        self.assertEqual(b300_env["CUDA_CACHE_PATH"], str(b300_cache / "cuda"))

    def test_vocoder_fraction_scales_down_on_high_vram_datacenter_gpus(self):
        self.assertEqual(self.settings.codec_fraction(97887), 0.08)   # RTX PRO 6000 (95.6 GiB)
        self.assertEqual(self.settings.codec_fraction(81559), 0.08)   # H100 (79.6 GiB)
        self.assertEqual(self.settings.codec_fraction(143771), 0.054) # H200 (140.4 GiB)
        self.assertEqual(self.settings.codec_fraction(183359), 0.043) # B200 (179.1 GiB)
        self.assertEqual(self.settings.codec_fraction(294912), 0.027) # B300 (288.0 GiB)
        self.assertEqual(self.settings_for(codec_memory=0.1).codec_fraction(294912), 0.1)
    def test_volume_commit_runs_only_on_modal(self):
        with patch.dict("os.environ", {}, clear=True), patch.object(server.threading, "Thread") as thread:
            server.persist_caches()
            thread.assert_not_called()
        with patch.dict("os.environ", {"H3_MODAL_COMMIT_VOLUME": "vol"}), \
                patch.object(server.threading, "Thread") as thread:
            server.persist_caches()
            thread.return_value.start.assert_called_once()

    def test_startup_breakdown_stamps_upstream_timings_after_the_launch_offset(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "server.log"
            path.write_bytes(b"Starting SGLang-Omni: --vocoder.factory.codec_path elapsed=1.00 s\n")
            timeline = server.StartupTimeline(path, path.stat().st_size)
            timeline.read(1)
            with path.open("ab") as stream:
                stream.write(b"\x1b[32m[tts_engine] Init parallel ends.\x1b[0m\nLoad weight end. elapsed=21.50 s, type=Dra")
            timeline.read(12)
            with path.open("ab") as stream:
                stream.write(b"ma3\rCapturing batches (bs=8)\r\nfirst-frame graphs for 16 requests, captured in 4.20 s\n"
                             b"Post-capture KV sizing: KV cache allocated. dtype: torch.bfloat16, #tokens: 250000\n"
                             b"Post-capture KV sizing: max_running_requests 32 -> 24\n")
            timeline.read(70)
            summary = timeline.summary(75)
        self.assertEqual(timeline.first_output, 12)
        self.assertIn("ready after 75s", summary[0])
        self.assertIn("first server output", summary[1])
        self.assertEqual([line.split("  ")[-1] for line in summary[2:]], [
            "Load weight end. elapsed=21.50 s, type=Drama3",
            "first-frame graphs for 16 requests, captured in 4.20 s",
            "Post-capture KV sizing: KV cache allocated. dtype: torch.bfloat16, #tokens: 250000",
            "Post-capture KV sizing: max_running_requests 32 -> 24",
        ])
        self.assertTrue(summary[2].strip().startswith("70s"))

    def test_startup_progress_is_not_written_back_into_the_server_log(self):
        instance = server.SglangOmniServer(self.settings)
        instance._log = MagicMock()
        instance.log_line("Starting SGLang-Omni (30s): loading", to_file=False)
        instance._log.write.assert_not_called()
        instance.log_line("SGLang-Omni ready after 40s")
        instance._log.write.assert_called_once()

    def test_sglang_command_and_payload(self):
        settings = self.settings_for(port=8096)
        instance = server.SglangOmniServer(settings)
        command = instance.command()
        self.assertEqual(command[1:3], ["serve", "--model-path"])
        self.assertEqual(command[command.index("--tts_engine.gpu_memory_fraction") + 1], "0.374")
        self.assertEqual(command[command.index("--tts_engine.engine.moe_runner_backend") + 1], "marlin")
        fp8_command = server.SglangOmniServer(self.settings_for(port=8096, checkpoint="fp8")).command()
        self.assertEqual(fp8_command[fp8_command.index("--tts_engine.gpu_memory_fraction") + 1], "0.513")
        self.assertNotIn("--tts_engine.engine.moe_runner_backend", fp8_command)
        self.assertEqual(command[command.index("--vocoder.gpu_memory_fraction") + 1], "0.08")
        self.assertEqual(command[command.index("--tts_engine.factory.max_running_requests") + 1], "32")
        self.assertEqual(command[command.index("--tts_engine.engine.cuda_graph_backend_prefill") + 1], "breakable")
        self.assertEqual(command[command.index("--tts_engine.factory.first_frame_cuda_graph_max_requests") + 1], "16")
        self.assertEqual(command[command.index("--vocoder.factory.window_cuda_graphs") + 1], "false")
        self.assertEqual(command[command.index("--vocoder.factory.stream_decode") + 1], "overlap")
        self.assertEqual(command[command.index("--vocoder.factory.codec_path") + 1],
                         str(settings.model_dir / "codec.pth"))  # offline: no S2-Pro Hub download
        self.assertEqual(settings.runtime_dir, settings.data_dir)
        payload = instance.payload(text="Hi.", reference=Path(self.temp.name) / "a.wav", transcript="Ref.",
                                   max_new_tokens=300, sampling={"temperature": 1.0, "top_p": 0.9, "top_k": 30})
        self.assertEqual(payload["references"], [{"audio_path": str((Path(self.temp.name) / "a.wav").resolve()),
                                                  "text": "Ref."}])
        self.assertNotIn("seed", payload)
        self.assertEqual((payload["top_k"], payload["max_new_tokens"]), (30, 300))
        sampling = {"temperature": 1.0, "top_p": 0.9, "top_k": 0}
        uncapped = instance.payload(text="Hi.", reference=Path(self.temp.name) / "a.wav",
                                   transcript="Ref.", max_new_tokens=300, sampling=sampling)
        self.assertEqual(uncapped["top_k"], 1 << 30)
        self.assertEqual(sampling["top_k"], 0)

    def test_a_loaded_server_is_reused_without_unloading_comfyui(self):
        instance = server.SglangOmniServer(self.settings)
        instance.running = lambda: True
        instance.healthy = lambda timeout=2.0: True
        free = MagicMock()
        instance.ensure_ready(free)
        free.assert_not_called()

    def test_cold_start_unloads_comfyui_only_when_the_gpu_lacks_room(self):
        instance = server.SglangOmniServer(self.settings_for(checkpoint="int4"))
        instance._start = MagicMock()
        instance._wait_healthy = MagicMock()
        free = MagicMock()
        # int4 reserves about 40.4 GiB of a 95.6 GiB GPU.
        with patch.object(server, "gpu_memory", return_value=(60 * 1024, 97887, "")):
            instance.ensure_ready(free)
        free.assert_not_called()
        instance.process = None
        with patch.object(server, "gpu_memory", side_effect=[(30 * 1024, 97887, ""), (30 * 1024, 97887, ""),
                                                             (90 * 1024, 97887, "")]):
            instance.ensure_ready(free)
        free.assert_called_once_with()

    def test_waking_unloads_comfyui_only_when_the_checkpoint_does_not_fit(self):
        instance = server.SglangOmniServer(self.settings)
        instance.running = lambda: True
        instance.healthy = lambda timeout=10: True
        asleep = MagicMock(required_vram=40 * 2**30)
        free = MagicMock()
        for free_mib, unloads in ((50 * 1024, 0), (20 * 1024, 1)):
            instance._checkpoint = asleep
            with patch.object(server, "gpu_memory", side_effect=[(free_mib, 97887, ""), (90 * 1024, 97887, "")]):
                instance.ensure_ready(free)
            self.assertEqual(free.call_count, unloads)
            self.assertIsNone(instance._checkpoint)
    def test_cold_start_frees_gpu_then_waits_for_health(self):
        instance = server.SglangOmniServer(self.settings)
        order = []
        instance._start = lambda: order.append("start")
        instance._wait_healthy = lambda progress: order.append("ready")
        instance.ensure_ready(lambda: order.append("free"))
        self.assertEqual(order, ["free", "start", "ready"])

    def test_failed_comfyui_release_prevents_server_start(self):
        instance = server.SglangOmniServer(self.settings)
        instance._start = MagicMock()
        with self.assertRaisesRegex(H3Error, "still reserved"):
            instance.ensure_ready(MagicMock(side_effect=H3Error("still reserved")))
        instance._start.assert_not_called()

    def test_start_is_refused_when_the_gpu_is_still_occupied(self):
        instance = server.SglangOmniServer(self.settings)
        instance._start = MagicMock()
        with patch.object(server, "gpu_memory", return_value=(1024.0, 97280.0, "1, python, 94000 MiB")), \
                self.assertRaisesRegex(H3Error, "Still holding VRAM: 1, python, 94000 MiB"):
            instance.ensure_ready(lambda: None)
        instance._start.assert_not_called()
        instance._wait_healthy = MagicMock()
        with patch.object(server, "gpu_memory", return_value=(90000.0, 97280.0, "")):
            instance.ensure_ready(lambda: None)
        instance._start.assert_called_once()
    def test_other_engines_release_the_servers_when_they_take_the_gpu(self):
        with patch.object(server, "release_all") as release_all:
            server.release_for_job("drama3")
            release_all.assert_not_called()
            server.release_for_job("qwen_image21")
            release_all.assert_called_once_with()

    def test_image_jobs_keep_an_awake_server_only_when_the_rest_of_the_gpu_fits_them(self):
        nvfp4 = server.SglangOmniServer(self.settings)
        int4 = server.SglangOmniServer(self.settings_for(checkpoint="int4"))
        fp8 = server.SglangOmniServer(self.settings_for(checkpoint="fp8"))
        for instance in (nvfp4, int4, fp8):
            instance.running = lambda: True
        with patch.object(server, "gpu_memory", return_value=(1024, 97887, "")):
            self.assertTrue(nvfp4.leaves_image_room())  # about 50 GiB outside the server
            self.assertTrue(int4.leaves_image_room())  # about 53 GiB outside the server
            self.assertFalse(fp8.leaves_image_room())  # about 37 GiB
            demanding = server.SglangOmniServer(self.settings_for(checkpoint="int4", image_room_gib=60))
            demanding.running = lambda: True
            self.assertFalse(demanding.leaves_image_room())
        int4._checkpoint = MagicMock()  # asleep: nothing to keep
        self.assertFalse(int4.leaves_image_room())
        int4._checkpoint = None
        with patch.object(server, "_SERVER", int4), patch.object(server, "release_all") as release_all, \
                patch.object(server, "gpu_memory", return_value=(1024, 97887, "")):
            for family in ("qwen_image21", "flux3", "moss_image", "fibo2"):
                server.release_for_job(family)
            release_all.assert_not_called()
            server.release_for_job("h3")  # video still takes the whole GPU
            release_all.assert_called_once_with()
        with patch.object(server, "_SERVER", fp8), patch.object(server, "release_all") as release_all, \
                patch.object(server, "gpu_memory", return_value=(1024, 97887, "")):
            server.release_for_job("flux3")
            release_all.assert_called_once_with()
    def test_the_job_lock_runs_claim_hooks_before_the_job(self):
        from h3_app.jobs import JobCoordinator

        coordinator = JobCoordinator()
        seen = []
        coordinator.add_gpu_claim_hook(seen.append)
        coordinator.add_gpu_claim_hook(seen.append)  # registered once
        with coordinator.run("owner", "flux3"):
            self.assertEqual(seen, ["flux3"])


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.runtime = SimpleNamespace(script_dir=root, comfy_dir=root / "ComfyUI", output_dir=root / "output",
                                       outputs_dir=root / "outputs")
        self.clips = {}
        for speaker in (0, 1):
            clip = root / f"voice{speaker}.wav"
            clip.write_bytes(audio.encode_wav(tone(1.0), RATE))
            self.clips[speaker] = str(clip)

    def run_route(self, request, speech, server_class=server.SglangOmniServer,
                  align=ValueError("no aligner in tests")):
        fake = MagicMock()
        fake.speech.side_effect = speech
        fake.payload.side_effect = server_class(None).payload
        with patch.dict("os.environ", {"H3_DRAMA3_SGLANG_DATA": str(Path(self.temp.name) / "data"),
                                       "H3_WORKSPACE_DIR": str(Path(self.temp.name) / "workspace")}), \
                patch.object(generate, "shared_server", return_value=fake), \
                patch.object(generate.environment, "prepare"), patch.object(generate, "ensure_model"), \
                patch.object(generate, "write_snapshot") as snapshot,                 patch("h3_app.drama3.serving.alignment.align_take", side_effect=align) as self.align_take:
            # Subtitle alignment would start the real Qwen3 tools worker; takes keep estimated timing.
            updates = list(generate.generate_drama3_served(request, runtime=self.runtime, free_gpu=lambda: None))
        return fake, updates, snapshot

    def request(self, text, **overrides):
        voices = tuple((speaker, path, f"<|speaker:{speaker}|> Reference {speaker}.") for speaker, path in self.clips.items())
        return Drama3Request(text, voices=voices, parallel=4, retries=2,
                             voice_names=((0, "Alice"), (1, "")), **overrides)
    def test_each_chunk_uses_its_speakers_voice_and_the_server_stays_loaded(self):
        # Lines name their speaker; older tags still mean an unnamed slot ("Speaker 1").
        script = "Alice: Hello there, friend.\n<|speaker:1|> [laughs] Hi Alice.\nalice: Ready to go?"
        fake, updates, snapshot = self.run_route(self.request(script),
                                                 lambda payload: float_wav(tone(expected_seconds(payload["input"]))))
        payloads = [call.args[0] for call in fake.speech.call_args_list]
        self.assertEqual(sorted(p["input"] for p in payloads), sorted(["Hello there, friend.", "[laughs] Hi Alice.", "Ready to go?"]))
        for payload in payloads:
            speaker = 1 if "Alice." in payload["input"] else 0
            self.assertTrue(Path(payload["references"][0]["audio_path"]).is_file())
            self.assertEqual(payload["references"][0]["text"], f"Reference {speaker}.")
            self.assertEqual({k: payload[k] for k in ("temperature", "top_p", "top_k")},
                             {"temperature": 1.0, "top_p": 0.9, "top_k": 1 << 30})
            self.assertLessEqual(payload["max_new_tokens"], 2048)
        fake.ensure_ready.assert_called_once()
        fake.release.assert_not_called()  # kept loaded for the next Drama 3 job
        self.assertIn("Alice: 2, Speaker 1: 1", updates[0].status)
        result = Path(updates[-1].output["value"])
        self.assertEqual(updates[-1].output["playback_position"], 0)
        self.assertTrue(result.name.startswith("Drama3_sglang_") and result.is_file())
        # A full 32-hex id lets the UI map Gradio's cached copy back to this file.
        self.assertRegex(result.name, r"_[0-9a-f]{32}\.mp3$")
        chunks = snapshot.call_args.args[1]["settings"]["chunks"]
        self.assertEqual([c["speaker"] for c in chunks], ["Alice", "Speaker 1", "Alice"])
        self.assertEqual(chunks[0]["name"], "Alice")

    def test_title_names_the_output_file(self):
        fake, updates, snapshot = self.run_route(
            self.request("<|speaker:0|> Hello there.", title="第一卷 青春/少时: Chapter 1"),
            lambda payload: float_wav(tone(expected_seconds(payload["input"]))))
        result = Path(updates[-1].output["value"])
        self.assertRegex(result.name, r"^第一卷_青春_少时_Chapter_1_\d{8}-\d{6}_[0-9a-f]{32}\.mp3$")
        self.assertEqual(snapshot.call_args.args[1]["settings"]["title"], "第一卷 青春/少时: Chapter 1")
        from h3_app.soundstage.results import script_fingerprint
        self.assertEqual(snapshot.call_args.args[1]["settings"]["script_fingerprint"],
                         script_fingerprint("<|speaker:0|> Hello there."))
        self.assertEqual(generate.title_stem(" <>? "), "Drama3_sglang")

    def test_sglang_route_sends_references_inline(self):
        def speech(payload):
            if "seed" in payload:
                raise H3Error("seed is not supported by this model")
            return float_wav(tone(2.0))

        fake, updates, snapshot = self.run_route(
            self.request("<|speaker:1|> Hi there."),
            speech, server_class=server.SglangOmniServer)
        payload = fake.speech.call_args.args[0]
        self.assertEqual(payload["references"][0]["text"], "Reference 1.")
        self.assertEqual(payload["temperature"], 1.0)
        self.assertEqual(snapshot.call_args.args[1]["settings"]["backend"], "SGLang-Omni")
        self.assertNotIn("seed", snapshot.call_args.args[1]["settings"])
        self.assertNotIn("seed", snapshot.call_args.args[1]["settings"]["chunks"][0])
        self.assertNotIn("seed", updates[-1].status)
    def test_silent_takes_are_retried_without_seed_control(self):
        attempts = []

        def speech(payload):
            self.assertNotIn("seed", payload)
            attempts.append(payload)
            return float_wav(np.zeros(RATE * 5, np.float32) if len(attempts) == 1 else tone(2.0))

        fake, updates, snapshot = self.run_route(self.request("<|speaker:0|> One two three four five."), speech)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(snapshot.call_args.args[1]["settings"]["chunks"][0]["attempts"], 2)
    def test_request_errors_surface(self):
        def speech(payload):
            raise H3Error("boom")

        with self.assertRaisesRegex(H3Error, "boom"):
            self.run_route(self.request("<|speaker:0|> Hello."), speech)
    def test_a_failed_chunk_returns_without_waiting_for_running_requests(self):
        import threading
        import time

        release = threading.Event()
        self.addCleanup(release.set)

        def speech(payload):
            if "fail" in payload["input"]:
                raise H3Error("boom")
            release.wait(30)  # an in-flight request the job must not wait for
            return float_wav(tone(1.0))

        started = time.monotonic()
        with self.assertRaisesRegex(H3Error, "boom"):
            self.run_route(self.request("<|speaker:0|> Slow line here.\n<|speaker:1|> This will fail."), speech)
        self.assertLess(time.monotonic() - started, 5)

    def test_dropped_connections_and_server_errors_are_retried(self):
        import requests

        failures = [requests.ConnectionError("reset"), server.SpeechRequestError("busy", 503)]

        def speech(payload):
            if failures:
                raise failures.pop(0)
            return float_wav(tone(1.0))

        request = Drama3Request("Hello.", voices=((0, self.clips[0], "Reference 0."),))
        with patch.object(generate, "TRANSPORT_BACKOFF_SECONDS", 0):
            fake, updates, _snapshot = self.run_route(request, speech)
        self.assertEqual(fake.speech.call_count, 3)
        self.assertIsNotNone(updates[-1].output)

    def test_word_timing_aligns_every_take_by_default(self):
        def align(take, *_args, **_kwargs):
            samples = len(audio.tidy_take(take.samples, take.rate))
            return [(0, samples)], [[("Hello", 0.0, samples / take.rate)]]

        def speech(payload):
            return float_wav(tone(expected_seconds(payload["input"])))

        voices = ((0, self.clips[0], "Reference 0."),)
        self.run_route(Drama3Request("Hello.", voices=voices, word_timing=False), speech, align=align)
        self.align_take.assert_not_called()
        _fake, _updates, snapshot = self.run_route(Drama3Request("Hello.", voices=voices),
                                                   speech, align=align)
        self.assertEqual(self.align_take.call_count, 1)  # the saved take is aligned, not spoken again
        settings = snapshot.call_args.args[1]["settings"]
        self.assertTrue(settings["word_timing"])
        self.assertTrue(settings["chunks"][0]["reused"])
        self.assertEqual([word["text"] for word in settings["chunks"][0]["lines"][0]["words"]], ["Hello"])

    def test_cue_alignment_only_aligns_takes_with_anchor_keywords(self):
        aligned_texts = []

        def align(take, *_args, **_kwargs):
            aligned_texts.append(take.chunk.text)
            samples = len(audio.tidy_take(take.samples, take.rate))
            return [(0, samples)], [[("door", 0.0, samples / take.rate)]]

        def speech(payload):
            return float_wav(tone(expected_seconds(payload["input"])))

        door_clip = Path(self.temp.name) / "door.wav"
        door_clip.write_bytes(audio.encode_wav(tone(0.5), 16000))

        script = (
            '<parallel>\n'
            '<sound name="door" anchor="door">Door sound</sound>\n'
            '<sequential>\n'
            '<|speaker:0|> Please open the door.\n'
            '<|speaker:1|> I am already outside.\n'
            '</sequential>\n'
            '</parallel>'
        )
        req = self.request(script, script_mode="Advanced (sound enhanced)",
                           sounds=(("door", str(door_clip), "Door sound", 1),),
                           word_timing=False)
        _fake, _updates, snapshot = self.run_route(req, speech, align=align)
        # The whole scene is aligned so a phrase crossing takes still resolves.
        self.assertEqual(aligned_texts, ["Please open the door.", "I am already outside."])
        chunks = snapshot.call_args.args[1]["settings"]["chunks"]
        self.assertTrue(all(chunk["lines"][0].get("words") for chunk in chunks))

    def test_cue_alignment_skips_scenes_without_the_phrase(self):
        aligned_texts = []

        def align(take, *_args, **_kwargs):
            aligned_texts.append(take.chunk.text)
            samples = len(audio.tidy_take(take.samples, take.rate))
            return [(0, samples)], [[("door", 0.0, samples / take.rate)]]

        door_clip = Path(self.temp.name) / "door.wav"
        door_clip.write_bytes(audio.encode_wav(tone(0.5), 16000))
        script = (
            '<parallel>\n'
            '<sound name="door" anchor="door">Door sound</sound>\n'
            '<|speaker:0|> Please open the door.\n'
            '</parallel>\n'
            '<parallel>\n'
            '<|speaker:1|> Another door, another day.\n'
            '</parallel>'
        )
        req = self.request(script, script_mode="Advanced (sound enhanced)",
                           sounds=(("door", str(door_clip), "Door sound", 1),),
                           word_timing=False)
        self.run_route(req, lambda payload: float_wav(tone(expected_seconds(payload["input"]))), align=align)
        self.assertEqual(aligned_texts, ["Please open the door."])

    def test_cue_alignment_matches_anchor_across_performance_markup(self):
        def align(take, *_args, **_kwargs):
            samples = len(audio.tidy_take(take.samples, take.rate))
            words = [(word, i * 0.2, (i + 1) * 0.2)
                     for i, word in enumerate(spoken_text(take.chunk.text).split())]
            return [(0, samples)], [words]

        door_clip = Path(self.temp.name) / "door.wav"
        door_clip.write_bytes(audio.encode_wav(tone(0.5), 16000))
        script = (
            '<parallel>\n'
            '<sound name="door" anchor="open the door">Door sound</sound>\n'
            '<|speaker:0|> Please open <emphasis>the door</emphasis> before leaving.\n'
            '</parallel>'
        )
        req = self.request(script, script_mode="Advanced (sound enhanced)",
                           sounds=(("door", str(door_clip), "Door sound", 1),),
                           word_timing=False)
        _fake, _updates, snapshot = self.run_route(
            req, lambda payload: float_wav(tone(expected_seconds(payload["input"]))), align=align)
        self.align_take.assert_called_once()
        settings = snapshot.call_args.args[1]["settings"]
        self.assertTrue(settings["chunks"][0]["lines"][0].get("words"))
        sound = settings["sounds"][0]
        self.assertGreater(sound["start"], 0)
        self.assertGreater(sound["end"], sound["start"])

    def test_unmatched_anchor_skips_single_line_alignment(self):
        door_clip = Path(self.temp.name) / "door.wav"
        door_clip.write_bytes(audio.encode_wav(tone(0.5), 16000))

        script = (
            '<parallel>\n'
            '<sound name="door" anchor="unheard">Door sound</sound>\n'
            '<sequential>\n'
            '<|speaker:0|> Please open the door.\n'
            '<|speaker:1|> I am already outside.\n'
            '</sequential>\n'
            '</parallel>'
        )
        req = self.request(script, script_mode="Advanced (sound enhanced)",
                           sounds=(("door", str(door_clip), "Door sound", 1),),
                           word_timing=False)
        self.run_route(req, lambda payload: float_wav(tone(expected_seconds(payload["input"]))))
        self.align_take.assert_not_called()

    def test_single_line_word_alignment_failure_is_reported(self):
        request = Drama3Request("Hello.", voices=((0, self.clips[0], "Reference 0."),), word_timing=True)
        _fake, updates, snapshot = self.run_route(request,
            lambda payload: float_wav(tone(expected_seconds(payload["input"]))), align=ValueError("no alignment"))
        self.assertIn("chunk 1: no alignment", updates[-1].status)
        self.assertIn("Generate / repair word alignment", updates[-1].status)
        self.assertIn("alignment", snapshot.call_args.args[1]["settings"]["chunks"][0])

    def test_repair_generated_result_uses_exact_saved_take_without_speech_or_remix(self):
        from h3_app.drama3.serving.alignment import repair_result
        from h3_app.provenance import write_snapshot, read_snapshot

        request = Drama3Request("Hello.", voices=((0, self.clips[0], "Reference 0."),))
        _fake, updates, snapshot = self.run_route(request,
            lambda payload: float_wav(tone(expected_seconds(payload["input"]))))
        path = Path(updates[-1].output["value"])
        write_snapshot(path, snapshot.call_args.args[1])
        before = (path.stat().st_mtime_ns, path.read_bytes())
        with patch.dict("os.environ", {"H3_WORKSPACE_DIR": str(Path(self.temp.name) / "workspace")}), \
                patch("h3_app.dubbing.tools.run", return_value={"bounds": [[.05, .2]],
                    "words": [[{"text": "Hello", "start": .05, "end": .2}]]}) as align, \
                patch.object(generate, "best_take", side_effect=AssertionError("must not generate")), \
                patch.object(generate, "_render_ast", side_effect=AssertionError("must not remix")):
            message = list(repair_result(path, self.runtime, free_gpu=lambda: None))[-1]
        self.assertIn("All word timings generated: 1/1", message)
        self.assertEqual(align.call_count, 1)
        self.assertTrue(read_snapshot(path)["settings"]["chunks"][0]["lines"][0]["words"])
        self.assertEqual(before, (path.stat().st_mtime_ns, path.read_bytes()))

    def test_client_errors_are_not_retried(self):
        def speech(payload):
            raise server.SpeechRequestError("bad request", 400)

        request = Drama3Request("Hello.", voices=((0, self.clips[0], "Reference 0."),))
        with patch.object(generate, "TRANSPORT_BACKOFF_SECONDS", 0), \
                self.assertRaisesRegex(H3Error, "bad request"):
            fake, _updates, _snapshot = self.run_route(request, speech)

    def test_failed_sound_generation_stops_before_any_speech(self):
        req = self.request('<|speaker:0|> Hello.\n<sound name="rain">Steady rain, 4 seconds</sound>',
                           script_mode="Advanced (sound enhanced)")
        fake = MagicMock()
        with patch("h3_app.stable_audio.generate_sound_references", side_effect=H3Error("no stable audio")), \
                patch.dict("os.environ", {"H3_DRAMA3_SGLANG_DATA": str(Path(self.temp.name) / "data")}), \
                patch.object(generate, "shared_server", return_value=fake), \
                self.assertRaisesRegex(H3Error, "no stable audio"):
            list(generate.generate_drama3_served(req, runtime=self.runtime, free_gpu=lambda: None))
        fake.ensure_ready.assert_not_called()
        fake.speech.assert_not_called()

    def test_unchanged_references_are_hashed_once(self):
        import os

        media = Path(self.temp.name) / "media"
        clip = Path(self.clips[0])
        with patch.object(generate.hashlib, "sha256", wraps=generate.hashlib.sha256) as sha:
            first = generate._staged_reference(str(clip), media)
            self.assertEqual(generate._staged_reference(str(clip), media), first)
            self.assertEqual(sha.call_count, 1)
            clip.write_bytes(audio.encode_wav(tone(2.0), RATE))
            os.utime(clip, ns=(1, 1))  # a changed clip is hashed again
            self.assertNotEqual(generate._staged_reference(str(clip), media), first)
            self.assertEqual(sha.call_count, 2)

    def test_a_repeated_sound_is_decoded_once(self):
        rain = Path(self.temp.name) / "rain.wav"
        rain.write_bytes(audio.encode_wav(tone(0.5), RATE))
        script = ('<sound name="rain">Rain, 1 second</sound>\n<|speaker:0|> Hello.\n'
                  '<sound name="rain">Rain, 1 second</sound>\n<|speaker:0|> Again.\n'
                  '<sound name="rain">Rain, 1 second</sound>')
        req = self.request(script, script_mode="Advanced (sound enhanced)",
                           sounds=(("rain", str(rain), "Rain, 1 second", 1),))
        with patch.object(audio, "load_audio_file", wraps=audio.load_audio_file) as load:
            fake, updates, _snapshot = self.run_route(req, lambda payload: float_wav(tone(0.6)))
        self.assertEqual(load.call_count, 1)
        self.assertTrue(Path(updates[-1].output["value"]).is_file())

    def test_duration_advisory_keeps_the_first_take_even_when_retries_enabled(self):
        fake, updates, snapshot = self.run_route(
            self.request("<|speaker:0|> One two three four five."),
            lambda payload: float_wav(tone(9.0)))  # long, but under this line's length cap
        self.assertEqual(fake.speech.call_count, 1)
        self.assertIn("Audio advisories (takes kept)", updates[-1].status)
        self.assertTrue(snapshot.call_args.args[1]["settings"]["chunks"][0]["warnings"])
    def test_speech_scoring_batches_by_speaker_and_flushes_partial_groups(self):
        script = "\n".join(["Alice: Hello.", "<|speaker:1|> Welcome."] * 6)
        request = self.request(script, speech_takes=3, word_timing=False)
        wav = float_wav(tone(1.0))
        with patch("h3_app.audio.decision_qc.evaluate_speech_lines",
                   side_effect=lambda lines, **kw: [None] * len(lines)) as score:
            fake, _, snapshot = self.run_route(request, lambda _: wav)
        self.assertEqual(fake.speech.call_count, 36)
        self.assertEqual(sorted(len(call.args[0]) for call in score.call_args_list), [1, 1, 5, 5])
        for call in score.call_args_list:
            self.assertEqual(len({line[1] for line in call.args[0]}), 1)
        chunks = snapshot.call_args.args[1]["settings"]["chunks"]
        self.assertEqual(len(chunks), 12)
        self.assertTrue(all(len(chunk["auditions"]) == 3 for chunk in chunks))

    def test_speech_auditions_rank_reuse_and_switch_without_generation(self):
        from dataclasses import replace
        from h3_app.soundstage.results import take_keys

        request = self.request("Alice: Hello.\nAlice: Another line.", speech_takes=3, word_timing=False)
        verdict = {"winner_index": 1, "all": [{"take_index": i, "score": score}
                                              for i, score in ((1, 94), (2, 80), (0, 72))]}
        with patch("h3_app.audio.decision_qc.evaluate_speech_lines", return_value=[verdict, verdict]) as score:
            fake, _, snapshot = self.run_route(request, lambda _: float_wav(tone(1.0)))
            self.assertEqual(fake.speech.call_count, 6)
            score.assert_called_once()
            self.assertEqual([len(line[0]) for line in score.call_args.args[0]], [3, 3])
        settings = snapshot.call_args.args[1]["settings"]
        self.assertEqual(len(take_keys(settings)), 6)
        first, second = settings["chunks"]
        rows = first["auditions"]
        self.assertEqual([row["score"] for row in rows], [72, 94, 80])
        self.assertTrue(rows[1]["auto"])
        self.assertEqual(first["take"], rows[1]["id"])
        switch = replace(request, remix_only=True, speech_pick=(first["take"], rows[0]["id"]))
        with patch.object(generate, "result_settings", return_value=settings):
            fake, _, snapshot = self.run_route(switch, AssertionError("Remix should never synthesize"))
            fake.speech.assert_not_called()
            with self.assertRaises(H3Error):
                self.run_route(replace(switch, speech_pick=(first["take"], second["take"])), None)
        remixed = snapshot.call_args.args[1]["settings"]
        self.assertEqual(remixed["chunks"][0]["take"], rows[0]["id"])
        self.assertEqual(remixed["chunks"][1]["take"], second["take"])
        self.assertEqual(take_keys(remixed), take_keys(settings))
        with (patch.object(generate, "result_settings", return_value=remixed),
              patch("h3_app.audio.decision_qc.evaluate_speech_takes_batch", return_value=None)):
            fake, _, snapshot = self.run_route(replace(request, regenerate=(rows[0]["id"],)), lambda _: float_wav(tone(1.0)))
        self.assertEqual(fake.speech.call_count, 3)
        latest = snapshot.call_args.args[1]["settings"]["chunks"][0]
        self.assertEqual(len(latest["auditions"]), 6)
        self.assertEqual(latest["take"], latest["auditions"][0]["id"])
        self.assertIsNone(latest["auditions"][0]["score"])

    def test_default_retries_still_check_takes_and_retry_clear_failures_once(self):
        request = Drama3Request("Hello.", voices=((0, self.clips[0], "Reference 0."),))
        self.assertEqual(request.retries, 0)
        fake, updates, snapshot = self.run_route(request, lambda payload: float_wav(tone(1.0)),
                                                 server_class=server.SglangOmniServer)
        self.assertEqual(fake.speech.call_count, 1)
        self.assertEqual(snapshot.call_args.args[1]["settings"]["retries"], 0)
        chunk = snapshot.call_args.args[1]["settings"]["chunks"][0]
        self.assertEqual(chunk["check"], "ok")
        self.assertAlmostEqual(chunk["seconds"], 1.0)
        self.assertNotIn("failed a check", updates[-1].status)

        # A silent take is a clear failure: generated once more, even with retries off.
        attempts = []

        def speech(payload):
            attempts.append(payload)
            return float_wav(np.zeros(RATE * 2, np.float32) if len(attempts) == 1 else tone(1.0))

        request = Drama3Request("Hello again.", voices=((0, self.clips[0], "Reference 0."),))
        _fake, updates, snapshot = self.run_route(request, speech, server_class=server.SglangOmniServer)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(snapshot.call_args.args[1]["settings"]["chunks"][0]["attempts"], 2)

        # Uncertain advisories are recorded but stay out of the status unless retries were asked for.
        request = Drama3Request("One two three four five.", voices=((0, self.clips[0], "Reference 0."),))
        fake, updates, snapshot = self.run_route(request, lambda payload: float_wav(tone(9.0)),
                                                 server_class=server.SglangOmniServer)
        self.assertEqual(fake.speech.call_count, 1)
        self.assertTrue(snapshot.call_args.args[1]["settings"]["chunks"][0]["warnings"])
        self.assertNotIn("Audio advisories", updates[-1].status)

    def test_results_are_stereo_with_characters_on_both_sides(self):
        _fake, updates, snapshot = self.run_route(
            self.request("Alice: Hello there, friend.\n<|speaker:1|> Hi Alice, good to see you."),
            lambda payload: float_wav(tone(1.0)))
        mixed = audio.load_audio_file(Path(updates[-1].output["value"]), RATE, stereo=True)
        chunks = snapshot.call_args.args[1]["settings"]["chunks"]

        def level(chunk, channel):
            start, end = int(chunk["start"] * RATE), int(chunk["end"] * RATE)
            return float(np.sqrt(np.mean(mixed[start:end, channel] ** 2)))

        self.assertGreater(level(chunks[0], 0), 1.5 * level(chunks[0], 1))  # Alice on the left
        self.assertGreater(level(chunks[1], 1), 1.5 * level(chunks[1], 0))  # Speaker 1 on the right
        self.assertAlmostEqual(audio.integrated_loudness(mixed, RATE), audio.TARGET_LUFS, delta=1.0)

    def test_every_speaker_needs_a_reference_voice(self):
        request = self.request("<|speaker:0|> Hi.\n<|speaker:3|> Who am I?")
        with self.assertRaisesRegex(H3Error, r"voice for Speaker 3\.$"):
            validate_request(request)

    def test_served_generation_renders_nested_sound_tree_pauses_and_speaker_effects(self):
        sfx_clip = Path(self.temp.name) / "thunder.wav"
        sfx_clip.write_bytes(audio.encode_wav(tone(0.5), RATE))
        auto_bgm = Path(self.temp.name) / "rain_bgm.wav"
        auto_bgm.write_bytes(audio.encode_wav(tone(1.0), RATE))

        script = (
            "<parallel>\n"
            '<sound loop="true" volume="0.2" name="rain_bgm">Steady rain, 4 seconds</sound>\n'
            "<sequential>\n"
            "<|speaker:0|> <phone_call> Hello? <#0.5#> Is anyone there?\n"
            "<parallel>\n"
            '<sound name="thunder">Loud thunderclap, 2 seconds</sound>\n'
            "<|speaker:1|> <robotic_voice> System online.\n"
            "</parallel>\n"
            "</sequential>\n"
            "</parallel>"
        )
        req = self.request(
            script,
            script_mode="Advanced (sound enhanced)",
            sounds=(("thunder", str(sfx_clip), "Loud thunderclap, 2 seconds", 2),),
        )
        with patch("h3_app.stable_audio.generate_sound_references", return_value={"rain_bgm": auto_bgm}) as gen_sounds:
            fake, updates, snapshot = self.run_route(req, lambda payload: float_wav(tone(0.6)))
        gen_sounds.assert_called_once()
        # 3 speech chunks: "Hello?", "Is anyone there?" (split across <#0.5#>), and "System online."
        self.assertEqual(fake.speech.call_count, 3)
        result_path = Path(updates[-1].output["value"])
        self.assertTrue(result_path.is_file())
        mixed = audio.load_audio_file(result_path, RATE)
        self.assertGreater(len(mixed) / RATE, 1.5)
        # Each line's place in the mix, for synced subtitles: in script order, inside the mix,
        # after the rain bed's lead-in, with the 0.5 s pause between the first two lines and the
        # parallel line after them.
        settings = snapshot.call_args.args[1]["settings"]
        spans = [(chunk["start"], chunk["end"]) for chunk in settings["chunks"]]
        self.assertAlmostEqual(spans[0][0], audio.SCENE_LEAD_IN_SECONDS, places=2)  # the bed opens the scene
        self.assertGreaterEqual(spans[1][0] - spans[0][1], 0.5 - 0.01)
        self.assertGreaterEqual(spans[2][0], spans[1][1])
        for start, end in spans:
            self.assertLess(start, end)
            self.assertLessEqual(end, settings["duration"])
        self.assertAlmostEqual(settings["duration"], len(mixed) / RATE, delta=0.1)
        # Each take here is one script line, so its one subtitle line spans the whole take.
        self.assertEqual([[(line["text"], line["start"], line["end"]) for line in chunk["lines"]]
                          for chunk in settings["chunks"]],
                         [[(chunk["text"], chunk["start"], chunk["end"])] for chunk in settings["chunks"]])
        # Sounds in playback order: the bed from the scene's start until past the last line,
        # and the thunder alongside the line it shares a block with, for its whole clip.
        rain, thunder = settings["sounds"]
        self.assertEqual((rain["name"], rain["loop"], rain["start"]), ("rain_bgm", True, 0.0))
        self.assertGreater(rain["end"], spans[2][1])
        self.assertLessEqual(rain["end"], settings["duration"])
        self.assertEqual((thunder["name"], thunder["loop"], thunder["start"]), ("thunder", False, spans[2][0]))
        self.assertAlmostEqual(thunder["end"] - thunder["start"], 0.5, delta=0.01)


class TreeAndSpeakerEffectsTests(unittest.TestCase):
    def test_nested_parallel_sequential_tree_and_pause_splitting(self):
        from h3_app.drama3.serving.planner import plan_turns_chunks
        from h3_app.drama3.serving.tree import (
            ParallelNode,
            PauseNode,
            SequentialNode,
            SoundNode,
            SpeechNode,
            extract_script_sounds,
            iter_speech_nodes,
            parse_drama3_tree,
        )

        script = (
            "<parallel>\n"
            '<sound loop="true" volume="0.2" name="tavern_bgm">Acoustic lute and tavern murmur, 15 seconds</sound>\n'
            "<sequential>\n"
            "<|speaker:0|> Welcome, traveler.\n"
            "<parallel>\n"
            '<sound name="mug_slam">Heavy wooden mug slamming on table, 2 seconds</sound>\n'
            "<|speaker:1|> <phone_call> Can you hear me? <#1.25#> <robotic_voice> Over and out.\n"
            "</parallel>\n"
            "</sequential>\n"
            "</parallel>"
        )
        root = parse_drama3_tree(script)
        self.assertEqual(len(root.children), 1)
        outer = root.children[0]
        self.assertIsInstance(outer, ParallelNode)
        self.assertIsInstance(outer.children[0], SoundNode)
        self.assertTrue(outer.children[0].loop)
        self.assertAlmostEqual(outer.children[0].volume, 0.2)
        self.assertEqual(outer.children[0].duration, 15)

        seq = outer.children[1]
        self.assertIsInstance(seq, SequentialNode)
        self.assertIsInstance(seq.children[0], SpeechNode)
        inner_par = seq.children[1]
        self.assertIsInstance(inner_par, ParallelNode)
        self.assertIsInstance(inner_par.children[0], SoundNode)
        inner_seq = inner_par.children[1]
        self.assertIsInstance(inner_seq, SequentialNode)
        self.assertIsInstance(inner_seq.children[0], SpeechNode)
        self.assertIsInstance(inner_seq.children[1], PauseNode)
        self.assertAlmostEqual(inner_seq.children[1].seconds, 1.25)
        self.assertIsInstance(inner_seq.children[2], SpeechNode)

        speech_nodes = iter_speech_nodes(root)
        self.assertEqual(len(speech_nodes), 3)
        self.assertEqual(speech_nodes[1].turns[0].speaker_effects, ("phone_call",))
        self.assertEqual(speech_nodes[2].turns[0].speaker_effects, ("phone_call", "robotic_voice"))

        # Planner does not merge turns with different speaker_effects
        chunks = plan_turns_chunks([t for node in speech_nodes for t in node.turns])
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[1].speaker_effects, ("phone_call",))
        self.assertEqual(chunks[2].speaker_effects, ("phone_call", "robotic_voice"))

        sounds = extract_script_sounds(script)
        self.assertEqual([s["name"] for s in sounds], ["tavern_bgm", "mug_slam"])
        self.assertEqual([s["duration"] for s in sounds], [15, 2])

    def test_all_twenty_speaker_effects_transform_audio_cleanly(self):
        from h3_app.drama3.serving.speaker_effects import (
            SPEAKER_EFFECTS,
            apply_speaker_effects,
            extract_speaker_effects,
        )

        self.assertEqual(len(SPEAKER_EFFECTS), 20)
        sample = tone(0.4)
        for effect in SPEAKER_EFFECTS:
            with self.subTest(effect=effect):
                cleaned, extracted = extract_speaker_effects(f"<{effect}> [calm] Testing {effect}.")
                self.assertEqual(extracted, (effect,))
                self.assertEqual(cleaned, f"[calm] Testing {effect}.")
                processed = apply_speaker_effects(sample, RATE, (effect,))
                self.assertEqual(processed.dtype, np.float32)
                self.assertGreater(len(processed), 0)
                self.assertTrue(np.all(np.isfinite(processed)))
                self.assertGreater(float(np.max(np.abs(processed))), 0.01)

    def test_fallback_pitch_shift_keeps_length_and_shifts_cleanly_to_the_end(self):
        from h3_app.drama3.serving.speaker_effects import _pitch_shift_preserve_len

        def spectrum(samples):
            magnitude = np.abs(np.fft.rfft(samples * np.hanning(samples.size))) ** 2
            return np.fft.rfftfreq(samples.size, 1 / RATE), magnitude

        for semitones in (6.0, -8.0):
            with self.subTest(semitones=semitones):
                source = tone(1.0)
                shifted = _pitch_shift_preserve_len(source, semitones)
                self.assertEqual(shifted.size, source.size)
                expected = 220 * 2 ** (semitones / 12)
                # A wrapped read position jumps the waveform; a clean shift never steps faster than the tone.
                max_slope = 0.3 * 2 * np.pi * expected / RATE
                self.assertLess(float(np.max(np.abs(np.diff(shifted[RATE // 10:-RATE // 10])))), 1.2 * max_slope)
                for segment in (shifted[RATE // 4:3 * RATE // 4], shifted[-4096:]):  # body and tail
                    freqs, power = spectrum(segment)
                    self.assertAlmostEqual(float(freqs[np.argmax(power)]), expected, delta=12)
                    # A wrapped read position spreads energy into buzz far from the shifted tone.
                    near = power[np.abs(freqs - expected) < 30].sum()
                    self.assertGreater(near / power.sum(), 0.9)

    def test_effects_keep_the_voices_level_and_stay_under_full_scale(self):
        from h3_app.drama3.serving import speaker_effects

        sample = tone(0.4)
        for gain in (6, 0.3):  # a hot or a quiet effect chain comes back to the voice's level
            with patch.object(speaker_effects, "_try_apply_pedalboard", lambda samples, *_a, g=gain: samples * g):
                processed = speaker_effects.apply_speaker_effects(sample, RATE, ("radio_broadcast",))
            self.assertAlmostEqual(float(np.max(np.abs(processed))), 0.3, places=2)
        with patch.object(speaker_effects, "_try_apply_pedalboard", lambda samples, *_a: samples * 6):
            processed = speaker_effects.apply_speaker_effects(sample * 3, RATE, ("megaphone",))  # +2 dB
        self.assertAlmostEqual(float(np.max(np.abs(processed))), 0.95, places=3)
        for effect in ("ghost_spirit", "walkie_talkie", "giant_titan"):  # pedalboard and fallback agree
            with self.subTest(effect=effect):
                board = speaker_effects.apply_speaker_effects(sample, RATE, (effect,))
                with patch.object(speaker_effects, "_try_apply_pedalboard", lambda *_a: None):
                    fallback = speaker_effects.apply_speaker_effects(sample, RATE, (effect,))
                self.assertLess(abs(20 * np.log10(np.std(board) / np.std(fallback))), 1.5)

    def test_bed_leads_in_fades_and_tails_past_the_speech(self):
        speech_track = tone(2.0)
        bgm_track = tone(0.6)  # shorter than speech, with loop=True loops to speech + the tail
        mix = audio.mix_parallel([(speech_track, False, False, 1.0), (bgm_track, True, True, 0.2)], RATE)
        lead, tail = int(audio.SCENE_LEAD_IN_SECONDS * RATE), int(audio.LOOP_TAIL_SECONDS * RATE)
        self.assertEqual(mix.speech_offset, lead)
        self.assertEqual(mix.advance, lead + len(speech_track))  # the bed's tail overlaps what follows
        self.assertEqual(len(mix.audio), lead + len(speech_track) + tail)
        self.assertLess(float(np.max(np.abs(mix.audio[:RATE // 50]))), 0.02)  # the bed fades in
        self.assertLess(float(np.max(np.abs(mix.audio[-RATE // 50:]))), 0.02)  # and out
        self.assertGreater(float(np.max(np.abs(mix.audio[lead // 2:lead]))), 0.01)  # the bed alone, rising

    def test_one_shot_sounds_play_out_past_short_speech(self):
        mix = audio.mix_parallel([{"audio": tone(1.0), "is_sound": False},
                                  {"audio": tone(5.0), "is_sound": True}], RATE)
        self.assertEqual(mix.speech_offset, 0)  # no bed, no lead-in
        self.assertEqual(mix.advance, RATE)
        self.assertEqual(len(mix.audio), 5 * RATE)  # the effect's tail is not cut
        sounds_only = audio.mix_parallel([{"audio": tone(2.0), "is_sound": True},
                                          {"audio": tone(3.0), "is_sound": True}], RATE)
        self.assertEqual(sounds_only.advance, 3 * RATE)
        # Each track's played length, in track order, for the result's sound timings.
        self.assertEqual(mix.sound_lengths, (0, 5 * RATE))
        self.assertEqual(audio.mix_parallel([{"audio": tone(0.0), "is_sound": True}], RATE).sound_lengths, (0,))

    def test_sound_tracks_duck_while_speech_is_audible(self):
        speech = np.concatenate([np.zeros(RATE, dtype=np.float32), tone(1.0), np.zeros(RATE, dtype=np.float32)])
        gain = audio.speech_duck_gain(np.concatenate([speech, np.zeros(2 * RATE, dtype=np.float32)]), RATE)

        def level(start, end):
            return float(np.mean(gain[int(start * RATE):int(end * RATE)]))

        self.assertAlmostEqual(level(0.0, 0.9), 1.0, places=3)  # before speech
        self.assertAlmostEqual(level(1.3, 1.9), 10 ** (-audio.DUCK_DEPTH_DB / 20), places=2)  # under speech
        # Held through a breath-length gap, then recovering.
        self.assertAlmostEqual(level(2.0, 2.0 + audio.DUCK_HOLD_SECONDS - 0.02), level(1.3, 1.9), places=2)
        self.assertGreater(level(2.5, 2.6), level(1.3, 1.9))
        self.assertAlmostEqual(level(4.5, 5.0), 1.0, delta=0.02)  # released

        noise = np.random.default_rng(0).uniform(-0.1, 0.1, 8 * RATE).astype(np.float32)

        def under_speech_ratio(loop):
            mix = audio.mix_parallel(
                [{"audio": speech, "is_sound": False}, {"audio": noise, "is_sound": True, "loop": loop}], RATE)
            start = mix.speech_offset
            bed = mix.audio[start:start + 3 * RATE] - speech
            # Measured after a looped bed's fade-in, before the speech.
            quiet = float(np.sqrt(np.mean(bed[int(0.4 * RATE):int(0.9 * RATE)] ** 2)))
            return float(np.sqrt(np.mean(bed[int(1.3 * RATE):int(1.9 * RATE)] ** 2))) / quiet

        # A looped bed ducks: BED_DUCK_DB overall, deeper in the presence band.
        self.assertLess(under_speech_ratio(loop=True), 0.5)
        self.assertAlmostEqual(under_speech_ratio(loop=False), 1.0, delta=0.1)  # a one-shot SFX stays in front

    def test_turn_gaps_follow_the_lines(self):
        self.assertEqual(audio.turn_gap("Hello.", "Hi.", True), audio.SAME_SPEAKER_GAP)
        self.assertEqual(audio.turn_gap("I only wanted to tell you that I —", "Stop.", False), audio.CUT_OFF_GAP)
        self.assertEqual(audio.turn_gap("你走吗？", "走。", False), audio.QUICK_REPLY_GAP)
        self.assertEqual(audio.turn_gap("Run! [laughs]", "Why?", False), audio.QUICK_REPLY_GAP)
        self.assertEqual(audio.turn_gap("Where were you?", "I was [sad, soft voice] at the grave.", False),
                         audio.WEIGHTED_GAP)
        self.assertEqual(audio.turn_gap("It rained.", "<reverb_small_room> We waited.", False), audio.TURN_GAP)
        self.assertEqual(audio.turn_gap("You lied to me!", "I [angry] had no choice.", False), audio.HEATED_GAP)
        self.assertEqual(audio.turn_gap("Get [shouting] out of here.", "Fine.", False), audio.HEATED_GAP)
        joined = audio.join_takes([("Mia", tone(1.0), "Wait —"), ("Leo", tone(1.0), "No.")], RATE)
        self.assertLess(audio.CUT_OFF_GAP, 0)  # the interruption overlaps the cut-off line's tail
        self.assertAlmostEqual(len(joined) / RATE, 2.0 + audio.CUT_OFF_GAP, places=2)
        short = audio.join_takes([("Mia", tone(0.2), "No —"), ("Leo", tone(1.0), "Yes.")], RATE)
        self.assertAlmostEqual(len(short) / RATE, 1.1, places=2)  # never overlapping past half a take

    def test_master_reaches_the_loudness_target_under_the_peak_ceiling(self):
        quiet = tone(6.0) * 0.3  # about -25 LUFS
        mastered = audio.master(quiet, RATE)
        self.assertAlmostEqual(audio.integrated_loudness(mastered, RATE), audio.TARGET_LUFS_MONO, delta=0.5)
        # Stereo measures both channels and aims 3 LU higher; a centred voice sounds as loud as mono did.
        stereo = audio.master(audio.pan_mono(quiet, 0.0), RATE)
        self.assertEqual(stereo.shape, (len(quiet), 2))
        self.assertAlmostEqual(audio.integrated_loudness(stereo, RATE), audio.TARGET_LUFS, delta=0.5)
        np.testing.assert_allclose(stereo[:, 0], mastered, atol=2e-3)  # each speaker plays what mono did
        hot = tone(6.0) * 0.3
        hot[3 * RATE:3 * RATE + RATE // 10] *= 3.0  # a peak far above the rest
        mastered = audio.master(hot, RATE)
        ceiling = 10 ** (audio.PEAK_CEILING_DBFS / 20)
        self.assertLessEqual(float(np.max(np.abs(mastered))), ceiling + 1e-6)
        # The limiter only touches the peak: the body keeps its level relative to the target.
        body = mastered[RATE:2 * RATE]
        self.assertAlmostEqual(float(np.max(np.abs(body))) / float(np.max(np.abs(hot[RATE:2 * RATE]))),
                               float(np.max(np.abs(mastered[5 * RATE:]))) / float(np.max(np.abs(hot[5 * RATE:]))),
                               places=3)
        self.assertEqual(audio.master(np.zeros(RATE, dtype=np.float32), RATE).size, RATE)

    def test_voices_pan_with_constant_power(self):
        voice = tone(1.0)
        for position in (-1.0, -0.3, 0.0, 0.45, 1.0):
            with self.subTest(position=position):
                placed = audio.pan_mono(voice, position)
                np.testing.assert_allclose(np.sum(placed ** 2, axis=1), voice ** 2, atol=1e-6)
        left = audio.pan_mono(voice, -0.3)
        self.assertGreater(float(np.abs(left[:, 0]).max()), float(np.abs(left[:, 1]).max()))

    def test_narrator_is_centred_and_characters_spread(self):
        from h3_app.drama3.serving.generate import CHARACTER_POSITIONS, speaker_positions
        from h3_app.drama3.serving.planner import Chunk

        chunks = [Chunk(i, speaker, "Hi.") for i, speaker in enumerate(["Narrator", "Mia", "Leo", "Mia", "Ann"])]
        self.assertEqual(speaker_positions(chunks), dict(zip(["Mia", "Leo", "Ann"], CHARACTER_POSITIONS)))
        self.assertEqual(speaker_positions(chunks[:2]), {})  # a narrator and one character stay centred

    def test_sounds_move_and_recede(self):
        from h3_app.drama3.serving.tree import parse_drama3_tree, iter_sound_nodes, parse_pan

        self.assertEqual(parse_pan("-0.5"), (-0.5, -0.5))
        self.assertEqual(parse_pan("-0.8, 0.2"), (-0.8, 0.2))
        self.assertEqual(parse_pan("-2 to 3"), (-1.0, 1.0))
        self.assertIsNone(parse_pan("left"))
        (steps,) = iter_sound_nodes(parse_drama3_tree(
            '<sound name="steps" pan="-1,1" distance="far">Steps</sound>\n<|speaker:0|> Hi.'))
        self.assertEqual((steps.pan, steps.distance), ((-1.0, 1.0), "far"))

        noise = np.random.default_rng(1).uniform(-0.3, 0.3, (2 * RATE, 2)).astype(np.float32)
        moving = audio.place_sound(noise, RATE, (-1.0, 1.0))
        first, last = moving[: RATE // 20], moving[-RATE // 20:]
        self.assertGreater(np.abs(first[:, 0]).mean(), 5 * np.abs(first[:, 1]).mean())  # starts left
        self.assertGreater(np.abs(last[:, 1]).mean(), 5 * np.abs(last[:, 0]).mean())  # ends right
        np.testing.assert_allclose(audio.place_sound(noise, RATE, (0.0, 0.0)), noise, atol=1e-6)

        far = audio.place_sound(noise, RATE, None, "far")

        def highs(samples):
            spectrum = np.abs(np.fft.rfft(samples[:, 0]))
            return spectrum[len(spectrum) // 4:].sum() / spectrum.sum()

        self.assertLess(highs(far), highs(noise) / 3)  # distance dulls a sound
        self.assertEqual(far.shape, noise.shape)

        # ... and its level survives the mix leveling every sound to the speech.
        speech = tone(2.0)

        def mixed_level(distance, volume):
            mix = audio.mix_parallel([{"audio": speech, "is_sound": False},
                                      {"audio": audio.place_sound(noise, RATE, None, distance), "is_sound": True,
                                       "volume": volume}], RATE).audio
            return float(np.sqrt(np.mean((mix - audio.as_stereo(speech)) ** 2)))

        for distance in ("near", "far"):
            with self.subTest(distance=distance):
                gain = audio.distance_gain(distance)
                self.assertAlmostEqual(mixed_level(distance, gain) / mixed_level(distance, 1.0), gain, places=3)
        self.assertLess(mixed_level("far", audio.distance_gain("far")), 0.5 * mixed_level("", 1.0))
        self.assertGreater(mixed_level("near", audio.distance_gain("near")), mixed_level("", 1.0))
        self.assertEqual(audio.place_sound(tone(1.0), RATE).shape, (RATE, 2))  # mono clips become stereo

    def test_one_shot_sounds_share_their_scenes_room(self):
        from h3_app.drama3.serving import generate
        from h3_app.drama3.serving.planner import plan_turns_chunks
        from h3_app.drama3.serving.tree import iter_sound_nodes, iter_speech_nodes, parse_drama3_tree

        def context(script):
            tree = parse_drama3_tree(script)
            node_chunks = {}
            for speech in iter_speech_nodes(tree):
                node_chunks[id(speech)] = plan_turns_chunks(speech.turns, start_index=len(node_chunks))
            temp = tempfile.TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            clip = Path(temp.name) / "knock.wav"
            clip.write_bytes(audio.encode_wav(tone(0.5), RATE))
            ctx = generate._Render(node_chunks, {}, {"knock": clip}, RATE, {}, {}, {})
            return tree, ctx

        tree, ctx = context("<parallel>\n<sound name=\"knock\">Knock</sound>\n<sequential>\n"
                            "<|speaker:0|> The fairy whispered.\n"
                            "<|speaker:1|> <fairy_tiny><reverb_small_room> Hush.\n"
                            "<|speaker:2|> <reverb_small_room> Why?\n</sequential>\n</parallel>")
        self.assertEqual(generate._scene_room(tree, ctx), "small_room")  # the narrator stays outside
        (knock,) = iter_sound_nodes(tree)
        calls = []
        with patch.object(generate, "apply_speaker_effects",
                          side_effect=lambda samples, rate, effects, **_: calls.append(effects) or samples):
            dry = generate._placed_sound(knock, ctx)
            self.assertEqual(calls, [])  # outside a scene: as recorded
            in_room = generate._placed_sound(knock, generate.replace(ctx, room="small_room"))
            self.assertEqual(calls, [])  # a real room is convolved, not a vocal effect
            self.assertGreater(len(in_room), len(dry))  # and rings on past the clip
            room = in_room[: len(dry)] - dry  # mixed beside the knock, which keeps its level
            self.assertLess(float(np.sqrt(np.mean(room ** 2))), 0.5 * float(np.sqrt(np.mean(dry ** 2))))
            generate._placed_sound(knock, generate.replace(ctx, room="underwater"))
            self.assertEqual(calls, [("underwater",)] * 2)  # a stylized place stays an effect, on each channel

        tree, ctx = context("<parallel>\n<sound name=\"knock\">Knock</sound>\n"
                            "<|speaker:1|> <reverb_small_room> Hush.\n</parallel>\n"
                            "<parallel>\n<|speaker:2|> <reverb_large_hall> Why?\n</parallel>")
        self.assertIsNone(generate._scene_room(tree, ctx))  # two places: no single room

    def test_speaker_gains_even_out_voice_levels_within_a_cap(self):
        from h3_app.drama3.serving.generate import MAX_SPEAKER_GAIN_DB, Take, speaker_gains
        from h3_app.drama3.serving.planner import Chunk

        def take(index, speaker, level):
            return Take(Chunk(index, speaker, "Hi."), tone(1.0) * level, RATE, 1, None)

        gains = speaker_gains({0: take(0, "A", 0.3), 1: take(1, "B", 0.15), 2: take(2, "C", 0.3),
                               3: take(3, "D", 0.01), 4: take(4, "E", 0.3)})
        self.assertAlmostEqual(gains["A"], 1.0, places=3)
        self.assertAlmostEqual(gains["B"], 2.0, delta=0.02)  # 6 dB quieter than the median
        self.assertAlmostEqual(gains["D"], 10 ** (MAX_SPEAKER_GAIN_DB / 20), places=3)  # capped
        self.assertEqual(speaker_gains({0: take(0, "A", 0.3)}), {})  # one voice: nothing to balance

    def test_loops_crossfade_their_seams(self):
        clip = np.linspace(0.0, 0.5, RATE, dtype=np.float32)  # ends far from where it starts
        looped = audio.loop_to_length(clip, 5 * RATE + 123, RATE)
        self.assertEqual(looped.size, 5 * RATE + 123)
        self.assertGreater(float(np.max(np.abs(np.diff(np.tile(clip, 2))))), 0.4)  # a hard cut jumps
        self.assertLess(float(np.max(np.abs(np.diff(looped)))), 0.01)
        np.testing.assert_allclose(looped[:RATE // 2], clip[:RATE // 2])  # first pass starts untouched

    def test_loops_end_where_the_clip_matches_its_start(self):
        t = np.arange(int(9.13 * RATE)) / RATE  # repeats every 0.35 s, cut mid-period
        clip = (np.sin(2 * np.pi * t / 0.7) * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
        overlap = RATE // 2
        end = audio.loop_end(clip, overlap, RATE)
        self.assertGreaterEqual(end, len(clip) - int(audio.LOOP_SEARCH_SECONDS * RATE))
        np.testing.assert_allclose(clip[end - overlap:end], clip[:overlap], atol=0.02)
        self.assertEqual(audio.loop_end(clip[:RATE], RATE // 2, RATE), RATE)  # too short to search


class LineSpeakerTests(unittest.TestCase):
    def speaker(self, speech):
        from h3_app.drama3.serving.speech import LineSpeaker

        fake = MagicMock()
        fake.speech.side_effect = speech
        fake.payload.side_effect = server.SglangOmniServer(None).payload
        speaker = LineSpeaker.__new__(LineSpeaker)
        speaker.server = fake
        return speaker, fake

    def test_lines_return_their_take_or_the_best_failed_attempt(self):
        good = "Hello there, friend."

        def speech(payload):
            return float_wav(tone(expected_seconds(payload["input"]) if payload["input"] == good else 0.0))

        speaker, fake = self.speaker(speech)
        lines = [("a", good, None, None), ("b", "Nobody answers this line.", None, None)]
        spoken = {line.key: line for batch in speaker.speak(lines, sampling={"temperature": 1.0}, parallel=2)
                  for line in batch}
        self.assertEqual(spoken["a"].problem, "")
        self.assertEqual(spoken["b"].problem, "no speech")
        # The failed line is tried once more; the good one only once.
        self.assertEqual(fake.speech.call_count, 2 + generate.AUTOMATIC_RETRIES)

    def test_keep_going_returns_a_rejected_line_without_audio_but_server_failures_still_stop(self):
        good = "Hello there, friend."

        def speech(payload):
            if payload["input"] != good:
                raise server.SpeechRequestError("bad request", 400)
            return float_wav(tone(expected_seconds(good)))

        lines = [("a", good, None, None), ("b", "Rejected line.", None, None)]
        speaker, _fake = self.speaker(speech)
        with self.assertRaisesRegex(server.SpeechRequestError, "bad request"):
            [line for batch in speaker.speak(lines, sampling={}, parallel=1) for line in batch]
        speaker, _fake = self.speaker(speech)
        spoken = {line.key: line for batch in speaker.speak(lines, sampling={}, parallel=2, keep_going=True)
                  for line in batch}
        self.assertEqual(spoken["a"].problem, "")
        self.assertEqual(spoken["b"].samples.size, 0)
        self.assertIn("generation failed: bad request", spoken["b"].problem)

        def silent(payload):
            if payload["input"] != good:
                raise server.SpeechRequestError("Request speech-1: Drama 3 generated no audio frames", 500)
            return float_wav(tone(expected_seconds(good)))

        # Empty generations use the take retry budget, rather than transport retries.
        speaker, fake = self.speaker(silent)
        spoken = {line.key: line for batch in speaker.speak(lines, sampling={}, parallel=1, keep_going=True)
                  for line in batch}
        self.assertEqual(spoken["b"].samples.size, 0)
        self.assertIn(server.NO_AUDIO_FRAMES, spoken["b"].problem)
        self.assertTrue(spoken["b"].no_audio)
        self.assertFalse(spoken["a"].no_audio)
        self.assertEqual(fake.speech.call_count, 2 + generate.AUTOMATIC_RETRIES)
        # Read from the whole response body, past the message's 500-character cut.
        self.assertTrue(server.SpeechRequestError("HTTP 500: " + "x" * 500, 500, no_audio=True).rejected_line)
        self.assertFalse(server.SpeechRequestError("HTTP 500: engine crashed", 500).rejected_line)

        def down(_payload):
            raise server.SpeechRequestError("server error", 503)

        speaker, _fake = self.speaker(down)
        with patch.object(generate, "TRANSPORT_BACKOFF_SECONDS", 0), \
                self.assertRaisesRegex(server.SpeechRequestError, "server error"):
            [line for batch in speaker.speak(lines[:1], sampling={}, parallel=1, keep_going=True) for line in batch]

    def test_empty_generation_is_retried_before_falling_back(self):
        good = "Hello there, friend."
        attempts = iter([server.SpeechRequestError(server.NO_AUDIO_FRAMES, 500),
                         float_wav(tone(expected_seconds(good)))])

        def speech(_payload):
            result = next(attempts)
            if isinstance(result, Exception):
                raise result
            return result

        speaker, fake = self.speaker(speech)
        spoken = [line for batch in speaker.speak([("a", good, None, None)], sampling={},
                                                  parallel=1, keep_going=True) for line in batch]
        self.assertEqual(fake.speech.call_count, 2)
        self.assertEqual(spoken[0].problem, "")
        self.assertFalse(spoken[0].no_audio)

    def test_completed_line_failure_is_delivered_before_another_request_stops_the_batch(self):
        from concurrent.futures import wait
        from h3_app.drama3.serving import speech

        speaker, _fake = self.speaker(None)

        def take(*_args, text, **_kwargs):
            if text == "Rejected line":
                raise server.SpeechRequestError("bad reference", 400)
            raise server.SpeechRequestError("server down", 503)

        with patch.object(generate, "best_take", side_effect=take), \
                patch.object(speech, "wait", side_effect=lambda futures, **_kw: wait(futures)):
            batches = speaker.speak([("a", "Rejected line", None, None), ("b", "Other line", None, None)],
                                     sampling={}, parallel=2, keep_going=True)
            completed = next(batches)
            self.assertEqual([line.key for line in completed], ["a"])
            self.assertIn("bad reference", completed[0].problem)
            with self.assertRaisesRegex(server.SpeechRequestError, "server down"):
                next(batches)


class TakeReuseTests(unittest.TestCase):
    setUp = GenerateTests.setUp
    run_route = GenerateTests.run_route
    request = GenerateTests.request
    SCRIPT = "<|speaker:0|> Hello there, friend.\n<|speaker:1|> [laughs] Hi Alice.\n<|speaker:0|> Ready to go?"

    @staticmethod
    def speech(payload):
        return float_wav(tone(expected_seconds(payload["input"])))

    def inputs(self, fake):
        return sorted(call.args[0]["input"] for call in fake.speech.call_args_list)

    def keys(self, snapshot):
        return [chunk["take"] for chunk in snapshot.call_args.args[1]["settings"]["chunks"]]

    def test_editing_one_line_only_generates_that_line(self):
        _fake, _updates, first = self.run_route(self.request(self.SCRIPT), self.speech)
        edited = self.SCRIPT.replace("Ready to go?", "Shall we go?")
        fake, updates, snapshot = self.run_route(self.request(edited), self.speech)
        self.assertEqual(self.inputs(fake), ["Shall we go?"])
        chunks = snapshot.call_args.args[1]["settings"]["chunks"]
        self.assertEqual([c["reused"] for c in chunks], [True, True, False])
        self.assertEqual(self.keys(snapshot)[:2], self.keys(first)[:2])
        self.assertIn("(2 reused)", updates[-1].status)

    def test_editing_a_consecutive_same_speaker_line_preserves_its_neighbors(self):
        script = "Alice: Hello there, friend.\nAlice: Ready to go?\nAlice: See you soon."
        _, _, first = self.run_route(self.request(script), self.speech)
        edited = script.replace("Ready to go?", "Shall we go?")
        fake, _, second = self.run_route(self.request(edited), self.speech)
        self.assertEqual(self.inputs(fake), ["Shall we go?"])
        self.assertEqual([chunk["reused"] for chunk in second.call_args.args[1]["settings"]["chunks"]],
                         [True, False, True])
        self.assertEqual(self.keys(first)[::2], self.keys(second)[::2])

    def test_legacy_merged_take_is_split_with_alignment_for_unchanged_lines(self):
        from dataclasses import replace
        from h3_app.provenance import write_snapshot
        from h3_app.drama3.serving.planner import plan_turns_chunks

        script = "Alice: Hello there, friend.\nAlice: Ready to go?\nAlice: See you soon."
        # Produce an old merged take using the original planner policy.
        def legacy(turns, **kwargs):
            return plan_turns_chunks(turns, **{key: value for key, value in kwargs.items() if key != "preserve_lines"})
        with patch.object(generate, "plan_turns_chunks", side_effect=legacy):
            _, updates, first = self.run_route(self.request(script), self.speech)
        previous = Path(updates[-1].output["value"])
        write_snapshot(previous, first.call_args.args[1])
        chunks = first.call_args.args[1]["settings"]["chunks"]
        self.assertEqual(len(chunks), 1)

        def align(take, *_args, **_kwargs):
            size = len(audio.tidy_take(take.samples, take.rate)) // 3
            return [(i * size, (i + 1) * size) for i in range(3)], [[], [], []]

        edited = script.replace("Ready to go?", "Shall we go?")
        with patch("h3_app.drama3.serving.incremental.align_take", side_effect=align):
            fake, _, second = self.run_route(replace(self.request(edited), previous_result=str(previous)), self.speech)
        self.assertEqual(self.inputs(fake), ["Shall we go?"])
        self.assertEqual([chunk["reused"] for chunk in second.call_args.args[1]["settings"]["chunks"]],
                         [True, False, True])
        # Remix keeps the original grouped take keys and needs no alignment or synthesis.
        with patch("h3_app.drama3.serving.incremental.align_take") as aligner:
            fake, _, remixed = self.run_route(
                replace(self.request(script), previous_result=str(previous), remix_only=True), self.speech)
        fake.speech.assert_not_called()
        aligner.assert_not_called()
        self.assertEqual(self.keys(remixed), self.keys(first))

        from h3_app.jobs import JobCancelled
        # Migration must honor cancellation even when there is no current job context.
        with patch("h3_app.drama3.serving.incremental.align_take", side_effect=JobCancelled("stopped")), \
                self.assertRaises(JobCancelled):
            self.run_route(replace(self.request(script), previous_result=str(previous)), self.speech)
        # An unavailable aligner regenerates only the still-missing original middle line.
        with patch("h3_app.drama3.serving.incremental.align_take", side_effect=ValueError("no alignment")):
            fake, _, _ = self.run_route(replace(self.request(script), previous_result=str(previous)), self.speech)
        self.assertEqual(self.inputs(fake), ["Ready to go?"])
        # Cached legacy speech must never be repurposed for a different sampling request.
        with patch("h3_app.drama3.serving.incremental.align_take") as aligner:
            fake, _, _ = self.run_route(
                replace(self.request(script), previous_result=str(previous), temperature=.8), self.speech)
        aligner.assert_not_called()
        self.assertEqual(self.inputs(fake), ["Hello there, friend.", "Ready to go?", "See you soon."])

    def test_unchanged_script_needs_no_server(self):
        self.run_route(self.request(self.SCRIPT), self.speech)
        fake, _updates, _snapshot = self.run_route(self.request(self.SCRIPT), self.speech)
        fake.speech.assert_not_called()
        fake.ensure_ready.assert_not_called()

    def test_regenerating_a_line_sends_exactly_one_request(self):
        _fake, _updates, first = self.run_route(self.request(self.SCRIPT), self.speech)
        line = self.keys(first)[1]
        fake, _updates, snapshot = self.run_route(self.request(self.SCRIPT, regenerate=(line,)), self.speech)
        self.assertEqual(self.inputs(fake), ["[laughs] Hi Alice."])
        self.assertEqual(self.keys(snapshot), self.keys(first))
        with self.assertRaisesRegex(H3Error, "changed since"):
            self.run_route(self.request(self.SCRIPT, regenerate=("0" * 32,)), self.speech)

    def test_cpu_remix_uses_snapshot_words_without_worker_or_alignment_cache(self):
        from h3_app.provenance import write_snapshot

        def align(take, *args, **kwargs):
            tokens = spoken_text(take.chunk.text).split()
            return [(0, round(.1 * len(tokens) * take.rate))], [
                [(word, i * .1, (i + 1) * .1) for i, word in enumerate(tokens)]]

        _, updates, first = self.run_route(self.request(self.SCRIPT, word_timing=True), self.speech, align=align)
        previous = Path(updates[-1].output["value"])
        snapshot = first.call_args.args[1]
        write_snapshot(previous, snapshot)
        request = self.request(self.SCRIPT, word_timing=True, previous_result=str(previous), remix_only=True)
        with patch.dict("os.environ", {"H3_CPU_ONLY": "1"}), patch("h3_app.dubbing.tools.run") as worker:
            fake, _, remixed = self.run_route(request, self.speech)
            fake.speech.assert_not_called()
            self.align_take.assert_not_called()
            original = snapshot["settings"]["chunks"]
            self.assertEqual([c["lines"] for c in remixed.call_args.args[1]["settings"]["chunks"]],
                             [c["lines"] for c in original])
            original[0]["alignment"]["audio"] = "changed"
            write_snapshot(previous, snapshot)
            with self.assertRaisesRegex(H3Error, "Missing matching word timings for 1 take"):
                self.run_route(request, self.speech)
            worker.assert_not_called()

    def test_saved_alignment_reverses_holds_and_speed_and_checks_text(self):
        from h3_app.drama3.serving.alignment import saved_alignment, take_audio_digest

        take = SimpleNamespace(samples=tone(1), rate=RATE, chunk=SimpleNamespace(lines=(), text="One two"))
        chunk = {"subtitle_timing": "aligned",
                 "alignment": {"audio": take_audio_digest(take.samples, RATE), "start": 10,
                               "scale": .5, "holds": [[.25, .5]]},
                 "lines": [{"text": "One two", "start": 10, "end": 10.625, "words": [
                     {"text": "One", "start": 10, "end": 10.125},
                     {"text": "two", "start": 10.375, "end": 10.625}]}]}
        self.assertEqual(saved_alignment(take, chunk),
                         ([(0, round(.75 * RATE))], [[("One", 0., .25), ("two", .25, .75)]]))
        chunk["lines"][0]["words"][1]["text"] = "three"
        self.assertIsNone(saved_alignment(take, chunk))

    def test_remix_uses_saved_takes_only(self):
        with self.assertRaisesRegex(H3Error, "3 line"):
            self.run_route(self.request(self.SCRIPT, remix_only=True), self.speech)
        self.run_route(self.request(self.SCRIPT), self.speech)
        fake, updates, _snapshot = self.run_route(self.request(self.SCRIPT, remix_only=True), self.speech)
        fake.speech.assert_not_called()
        fake.ensure_ready.assert_not_called()
        self.assertTrue(Path(updates[-1].output["value"]).is_file())

    def test_repeated_lines_keep_independent_takes_when_remixed_and_regenerated(self):
        from dataclasses import replace

        script = "<|speaker:0|> Hello.\n<|speaker:1|> What?\n<|speaker:0|> Hello."
        request = replace(self.request(script), parallel=1)
        durations = iter((1.0, 1.5, 2.0))
        with patch.object(audio, "save_mp3") as save:
            _fake, _updates, first = self.run_route(request, lambda payload: float_wav(tone(next(durations))))
            original_mix = save.call_args.args[0].copy()
            keys = self.keys(first)
            self.assertEqual(len(set(keys)), 3)
            fake, _updates, snapshot = self.run_route(replace(request, remix_only=True), self.speech)
            fake.speech.assert_not_called()
            fake.ensure_ready.assert_not_called()
            np.testing.assert_array_equal(save.call_args.args[0], original_mix)

            fake, _updates, snapshot = self.run_route(
                replace(request, regenerate=(keys[2],)), lambda payload: float_wav(tone(3.0)))
            self.assertEqual(self.inputs(fake), ["Hello."])
            self.assertEqual(self.keys(snapshot), keys)
            chunks = snapshot.call_args.args[1]["settings"]["chunks"]
            self.assertEqual([chunk["reused"] for chunk in chunks], [True, True, False])
            self.assertEqual([chunk["seconds"] for chunk in chunks], [1.0, 1.5, 3.0])
            regenerated_mix = save.call_args.args[0].copy()
            fake, _updates, _snapshot = self.run_route(replace(request, remix_only=True), self.speech)
            fake.speech.assert_not_called()
            np.testing.assert_array_equal(save.call_args.args[0], regenerated_mix)

            # Inserting unrelated dialogue must not invalidate either repeated take.
            edited = "<|speaker:1|> Listen.\n" + script
            fake, _updates, snapshot = self.run_route(replace(request, text=edited), self.speech)
            self.assertEqual(self.inputs(fake), ["Listen."])
            self.assertEqual(self.keys(snapshot)[1:], keys)

    def test_failed_generated_takes_are_not_cached_and_are_retried(self):
        def silent_reply(payload):
            if payload["input"] == "Ready to go?":
                return float_wav(tone(0.0, silent_tail=expected_seconds(payload["input"])))
            return self.speech(payload)

        _fake, _updates, failed = self.run_route(self.request(self.SCRIPT), silent_reply)
        failed_key = self.keys(failed)[2]
        self.assertFalse((Path(self.temp.name) / "workspace" / "drama3_takes" / f"{failed_key}.wav").exists())
        fake, updates, snapshot = self.run_route(self.request(self.SCRIPT), self.speech)
        self.assertEqual(self.inputs(fake), ["Ready to go?"])
        chunks = snapshot.call_args.args[1]["settings"]["chunks"]
        self.assertEqual([chunk["reused"] for chunk in chunks], [True, True, False])
        self.assertTrue(all(chunk["ok"] for chunk in chunks))

    def test_old_failed_cached_take_cannot_remix_and_generate_retries_it(self):
        from h3_app.drama3.serving import takes as take_store

        _fake, _updates, first = self.run_route(self.request(self.SCRIPT), self.speech)
        key = self.keys(first)[2]
        root = Path(self.temp.name) / "workspace" / "drama3_takes"
        take_store.save_take(root, key, float_wav(np.zeros(RATE, np.float32)))
        with self.assertRaisesRegex(H3Error, "Cannot remix failed saved takes.*chunk 3: no speech"):
            self.run_route(self.request(self.SCRIPT, remix_only=True), self.speech)
        fake, _updates, snapshot = self.run_route(self.request(self.SCRIPT), self.speech)
        self.assertEqual(self.inputs(fake), ["Ready to go?"])
        self.assertTrue(all(chunk["ok"] for chunk in snapshot.call_args.args[1]["settings"]["chunks"]))

    def test_unreadable_takes_are_generated_again(self):
        _fake, _updates, first = self.run_route(self.request(self.SCRIPT), self.speech)
        broken = Path(self.temp.name) / "workspace" / "drama3_takes" / f"{self.keys(first)[0]}.wav"
        broken.write_bytes(b"not a wav")
        fake, _updates, _snapshot = self.run_route(self.request(self.SCRIPT), self.speech)
        self.assertEqual(self.inputs(fake), ["Hello there, friend."])
        self.assertEqual(audio.decode_wav(broken.read_bytes())[1], RATE)

    def test_take_identity_and_pruning(self):
        from h3_app.drama3.serving import takes

        base = dict(speaker=0, text="Hi.", reference="abc", transcript="Ref.",
                    sampling={"temperature": 1.0, "top_p": 0.9, "top_k": 30}, max_new_tokens=256)
        key = takes.take_key(**base)
        for change in ({"speaker": 1}, {"text": "Hi!"}, {"reference": "abd"}, {"transcript": "Ref"},
                       {"sampling": {**base["sampling"], "top_k": 0}}, {"max_new_tokens": 300},
                       {"engine": "comfyui:drama3_comfy_w4a8"}):
            with self.subTest(change=change):
                self.assertNotEqual(takes.take_key(**{**base, **change}), key)
        self.assertEqual(takes.take_key(**base, engine=None), key)
        self.assertNotEqual(
            takes.take_key(**base, engine="comfyui:drama3_comfy_w4a8"),
            takes.take_key(**base, engine="comfyui:drama3_comfy_fp8"),
        )
        root = Path(self.temp.name) / "takes"
        takes.save_take(root, key, audio.encode_wav(tone(0.5), RATE))
        takes.prune(root)
        self.assertIsNotNone(takes.load_take(root, key))
        takes.prune(root, now=10**12)
        self.assertIsNone(takes.load_take(root, key))


class A100StartupAndComfyGlobalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.runtime = SimpleNamespace(
            script_dir=self.root,
            comfy_dir=self.root / "ComfyUI",
            comfy_url="http://127.0.0.1:8188",
            input_dir=self.root / "ComfyUI" / "input",
            output_dir=self.root / "ComfyUI" / "output",
            outputs_dir=self.root / "outputs",
            request_timeout=30.0,
            generation_timeout=300.0,
            poll_seconds=0.05,
        )
        self.runtime.input_dir.mkdir(parents=True, exist_ok=True)
        self.runtime.output_dir.mkdir(parents=True, exist_ok=True)
        self.runtime.outputs_dir.mkdir(parents=True, exist_ok=True)

    def test_a100_prefill_graph_startup_timeout_and_fp8_guard(self):
        with patch.dict("os.environ", {"H3_GPU_PROFILE": "a100"}, clear=True):
            a100_settings = server.ServerSettings.from_environment(self.runtime)
        self.assertEqual(a100_settings.checkpoint, "nvfp4")
        self.assertEqual(a100_settings.prefill_cuda_graph, "disabled")

        instance = server.SglangOmniServer(a100_settings)
        cmd = instance.command()
        self.assertEqual(cmd[cmd.index("--tts_engine.engine.cuda_graph_backend_prefill") + 1], "disabled")
        env = instance.server_env()
        self.assertEqual(env["SGLANG_OMNI_STARTUP_TIMEOUT"], "1800")

        with patch.dict("os.environ", {"H3_GPU_PROFILE": "a100", "H3_DRAMA3_SGLANG_PREFILL_GRAPH": "breakable",
                                       "SGLANG_OMNI_STARTUP_TIMEOUT": "2400"}, clear=True):
            override = server.ServerSettings.from_environment(self.runtime)
            self.assertEqual(override.prefill_cuda_graph, "breakable")
            self.assertEqual(server.SglangOmniServer(override).server_env()["SGLANG_OMNI_STARTUP_TIMEOUT"], "2400")

        with self.assertRaisesRegex(ValueError, "H3_DRAMA3_SGLANG_PREFILL_GRAPH"):
            server.ServerSettings(venv=self.root, data_dir=self.root, model_root=self.root,
                                  prefill_cuda_graph="full")

        with patch.dict("os.environ", {"H3_GPU_PROFILE": "a100"}):
            fp8_on_a100 = server.SglangOmniServer(server.ServerSettings(
                venv=self.root, data_dir=self.root, model_root=self.root, checkpoint="fp8"))
            with self.assertRaisesRegex(H3Error, "SM89\\+"):
                fp8_on_a100.ensure_ready(MagicMock())

    def test_comfy_graph_builder_reference_and_voice_design(self):
        from h3_app.workflows.drama3 import build_drama3_comfy_graph

        graph, save_node = build_drama3_comfy_graph(
            text="<|speaker:2|> 我要去银行{yin2 hang2}。",
            model_file="drama3_w4a8experts_bf16.safetensors",
            codec_file="drama3_codec.safetensors",
            seed=42,
            temperature=0.9,
            top_p=0.95,
            top_k=50,
            max_frames=512,
            reference_audio="drama3_comfy_refs/ref.wav",
            reference_transcript="<|speaker:2|> Reference speech.",
            experts="in VRAM",
        )
        gen = next(node["inputs"] for node in graph.values() if node["class_type"] == "Drama3Generate")
        enc = next(node["inputs"] for node in graph.values() if node["class_type"] == "Drama3EncodeVoice")
        dec = next(node["inputs"] for node in graph.values() if node["class_type"] == "Drama3Decode")
        loader = next(node["inputs"] for node in graph.values() if node["class_type"] == "Drama3Loader")
        self.assertEqual(graph[save_node]["class_type"], "SaveAudio")
        self.assertTrue(graph[save_node]["inputs"]["filename_prefix"].startswith(".processing/drama3_comfy/"))
        self.assertIn("voices.voice0", gen)
        self.assertFalse(gen["split_long_text"])
        self.assertEqual(gen["speakers"], "together")
        self.assertIn("<|speaker:0|>", gen["text"])
        self.assertIn("<|phoneme_start|>yin2<|phoneme_end|>", gen["text"])
        self.assertEqual(enc["transcript"], "Reference speech.")
        self.assertFalse(dec["shorten_long_pauses"])
        self.assertEqual(loader["experts"], "in VRAM")

        design_graph, _ = build_drama3_comfy_graph(
            text="[Warm] Hello there.",
            model_file="drama3_w4a8experts_bf16.safetensors",
            codec_file="drama3_codec.safetensors",
            seed=7,
            temperature=1.0,
            top_p=0.9,
            top_k=0,
            max_frames=300,
        )
        types = {node["class_type"] for node in design_graph.values()}
        self.assertNotIn("LoadAudio", types)
        self.assertNotIn("Drama3EncodeVoice", types)
        design_gen = next(node["inputs"] for node in design_graph.values() if node["class_type"] == "Drama3Generate")
        self.assertNotIn("voices.voice0", design_gen)

    def test_comfy_server_ensure_ready_speech_cleanup_and_retry(self):
        from h3_app.drama3.serving import comfy as comfy_mod
        from h3_app.workflows.drama3 import DRAMA3_COMFY_REQUIRED_NODES

        backend = comfy_mod.ComfyDrama3Server(self.runtime, model_key="drama3_comfy_w4a8")
        free_gpu = MagicMock()
        info = {name: {} for name in DRAMA3_COMFY_REQUIRED_NODES}

        saved_rel = Path(".processing/drama3_comfy/take_1.flac")
        saved_file = self.runtime.output_dir / saved_rel
        saved_file.parent.mkdir(parents=True, exist_ok=True)
        saved_file.write_bytes(b"fake-flac")

        def fake_submit(graph, _client_id, job=None):
            save_id = next(nid for nid, node in graph.items() if node["class_type"] == "SaveAudio")
            history = {
                "outputs": {
                    save_id: {"audio": [{"filename": saved_rel.name, "subfolder": ".processing/drama3_comfy", "type": "output"}]}
                }
            }
            return SimpleNamespace(submission=SimpleNamespace(progress=lambda: iter(()), history=lambda: history))

        fake_runner = SimpleNamespace(submit=fake_submit)
        with patch.object(comfy_mod.ComfyClient, "object_info", return_value=info), \
                patch.object(comfy_mod, "ensure_models") as ensure, \
                patch.object(comfy_mod.server, "stop_all") as stop_sglang, \
                patch.object(comfy_mod.server, "reclaim_audio_tools") as reclaim, \
                patch.object(comfy_mod.comfy_speech, "ExecutionRunner", return_value=fake_runner), \
                patch.object(comfy_mod.comfy_speech.pcm, "load_audio_file", return_value=np.zeros(100, dtype=np.float32)):
            backend.ensure_ready(free_gpu, lambda _m: None, warmup=True)

        free_gpu.assert_not_called()
        stop_sglang.assert_called_once()
        reclaim.assert_called_once()
        ensure.assert_called_once()
        self.assertFalse(saved_file.exists())

        # Silent attempt raises SpeechRequestError(no_audio=True) and retries with a new seed.
        from h3_app.jobs import CURRENT_JOB, Job

        seeds = []
        observed_prompt_ids = []
        saved_file.write_bytes(b"fake-flac-1")
        samples_seq = iter((np.zeros(0, dtype=np.float32), tone(1.0)))

        def capture_load(_path, _rate, **_kw):
            return next(samples_seq)

        def recording_submit(graph, _client_id, job=None):
            self.assertIsNone(job)  # multi-chunk runs do not bloat job.ledger
            gen = next(node["inputs"] for node in graph.values() if node["class_type"] == "Drama3Generate")
            seeds.append(gen["seed"])
            saved_file.write_bytes(b"fake-flac-attempt")
            save_id = next(nid for nid, node in graph.items() if node["class_type"] == "SaveAudio")
            history = {
                "outputs": {
                    save_id: {"audio": [{"filename": saved_rel.name, "subfolder": ".processing/drama3_comfy", "type": "output"}]}
                }
            }

            def progress():
                current = CURRENT_JOB.get()
                if current is not None:
                    observed_prompt_ids.append(current.prompt_id)
                return iter(())

            res = SimpleNamespace(submission=SimpleNamespace(progress=progress, history=lambda: history))
            return res

        fake_runner.submit = recording_submit
        active_job = Job("owner", "drama3")
        token = CURRENT_JOB.set(active_job)
        try:
            with patch.object(comfy_mod.comfy_speech, "ExecutionRunner", return_value=fake_runner), \
                    patch.object(comfy_mod.comfy_speech.pcm, "load_audio_file", side_effect=capture_load):
                attempt = generate.best_take(
                    backend, text="Hello world.", reference=None, transcript=None,
                    max_new_tokens=400, sampling={"temperature": 1.0, "top_p": 0.9, "top_k": 0},
                    attempts=2, stopped=generate.threading.Event(),
                )
        finally:
            CURRENT_JOB.reset(token)
        self.assertEqual(attempt.number, 2)
        self.assertEqual(len(seeds), 2)
        self.assertNotEqual(seeds[0], seeds[1])
        self.assertEqual(len(observed_prompt_ids), 2)
        self.assertTrue(all(observed_prompt_ids))
        self.assertIsNone(active_job.prompt_id)
        self.assertEqual(active_job.ledger, [])
        self.assertFalse(saved_file.exists())

    def test_comfy_backend_runs_sequentially_in_speech_voice_design_and_dubbing(self):
        import threading
        from h3_app.drama3 import voice_design as drama3_voice_design
        from h3_app.drama3.serving import comfy as comfy_mod, speech as speech_mod
        from h3_app.workflows.drama3 import DRAMA3_COMFY_REQUIRED_NODES

        clip = self.root / "voice.wav"
        clip.write_bytes(float_wav(tone(1.5)))
        info = {name: {} for name in DRAMA3_COMFY_REQUIRED_NODES}

        in_flight = 0
        max_in_flight = 0
        counter = 0
        guard = threading.Lock()

        def make_fake_runner():
            def fake_submit(graph, _cid, job=None):
                nonlocal in_flight, max_in_flight, counter
                with guard:
                    in_flight += 1
                    max_in_flight = max(max_in_flight, in_flight)
                    counter += 1
                    idx = counter
                try:
                    import time as _time
                    _time.sleep(0.02)
                    saved = self.runtime.output_dir / ".processing" / "drama3_comfy" / f"take_{idx}.flac"
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    saved.write_bytes(b"x")
                    save_id = next(nid for nid, node in graph.items() if node["class_type"] == "SaveAudio")
                    history = {"outputs": {save_id: {"audio": [{"filename": saved.name, "subfolder": ".processing/drama3_comfy", "type": "output"}]}}}
                    return SimpleNamespace(submission=SimpleNamespace(progress=lambda: iter(()), history=lambda: history))
                finally:
                    with guard:
                        in_flight -= 1
            return SimpleNamespace(submit=fake_submit)

        with patch.dict("os.environ", {"H3_DRAMA3_BACKEND": "comfyui", "H3_DRAMA3_COMFY_MODEL": "drama3_comfy_w4a8",
                                       "H3_WORKSPACE_DIR": str(self.root / "ws")}), \
                patch.object(comfy_mod.ComfyClient, "object_info", return_value=info), \
                patch.object(comfy_mod, "ensure_models"), \
                patch.object(comfy_mod.server, "stop_all"), \
                patch.object(comfy_mod.server, "reclaim_audio_tools"), \
                patch.object(comfy_mod.comfy_speech, "ExecutionRunner", side_effect=lambda *_a, **_k: make_fake_runner()), \
                patch.object(comfy_mod.comfy_speech.pcm, "load_audio_file", side_effect=lambda *_a, **_k: tone(1.0)), \
                patch.object(audio, "save_mp3"), \
                patch.object(generate, "write_snapshot") as snap, \
                patch.object(generate, "persist_caches") as persist:
            req = Drama3Request("<|speaker:0|> First.\n<|speaker:1|> Second.\n<|speaker:0|> Third.",
                                ((0, str(clip), "Ref zero."), (1, str(clip), "Ref one.")),
                                1.0, 0.9, 0, 8192, 8, 0, word_timing=False)
            updates = list(generate.generate_drama3_served(req, runtime=self.runtime, free_gpu=MagicMock()))
            self.assertEqual(max_in_flight, 1)
            self.assertIn("ComfyUI", updates[-1].status)
            self.assertEqual(snap.call_args.args[1]["settings"]["backend"], "ComfyUI")
            self.assertEqual(snap.call_args.args[1]["settings"]["drama3_model"], "drama3_comfy_w4a8")
            persist.assert_not_called()

            # Voice design via ComfyUI also runs sequentially (workers=1).
            max_in_flight = 0
            results = [item for item in drama3_voice_design.generate_drama3_references(
                {0: ("Warm", "Hello one."), 1: ("Calm", "Hello two.")},
                Drama3Request("", (), 1.0, 0.9, 0, 2000, 8, 0),
                self.runtime, SimpleNamespace(models=MagicMock()), free_gpu=MagicMock(),
            ) if isinstance(item, drama3_voice_design.DesignResult)]
            self.assertEqual(max_in_flight, 1)
            self.assertTrue(all(res.audio for res in results))

            # Dubbing LineSpeaker via ComfyUI runs sequentially too.
            max_in_flight = 0
            speaker = speech_mod.LineSpeaker(self.runtime)
            self.assertEqual(speaker.take_engine_id, "comfyui:drama3_comfy_w4a8")
            list(speaker.ready(MagicMock()))
            ref = speaker.reference(clip)
            spoken = [line for batch in speaker.speak(
                [(0, "Line zero.", ref, "Ref zero."), (1, "Line one.", ref, "Ref zero.")],
                sampling={"temperature": 1.0, "top_p": 0.9, "top_k": 0}, parallel=6,
            ) for line in batch]
            self.assertEqual(max_in_flight, 1)
            self.assertEqual(len(spoken), 2)

    def test_global_drama3_settings_persistence_and_system_ui_updates(self):
        from h3_app.drama3.serving import config as d3_config
        from h3_app.jobs import JobCoordinator
        from h3_app.workspace_store import WorkspaceStore
        from h3_ui import application

        store = WorkspaceStore(self.root / "ws_store")
        jobs = JobCoordinator()
        jobs.configure(store)
        try:
            store.set_setting("custom.key", "custom.val")
            reopened = WorkspaceStore(store.root)
            self.assertEqual(reopened.get_setting("custom.key"), "custom.val")
            reopened.delete_setting("custom.key")
            self.assertIsNone(reopened.get_setting("custom.key"))

            with patch.object(d3_config, "JOBS", jobs), patch.object(server, "JOBS", jobs, create=True):
                d3_config.save_drama3_settings(d3_config.Drama3GlobalSettings(
                    backend="comfyui", sglang_checkpoint="int4",
                    comfy_model="drama3_comfy_w6a8", comfy_experts="in RAM",
                ), store=store)
                loaded = d3_config.load_drama3_settings(store)
                self.assertEqual(loaded.backend, "comfyui")
                self.assertEqual(loaded.comfy_model, "drama3_comfy_w6a8")
                self.assertEqual(loaded.comfy_experts, "in RAM")
                with patch.dict("os.environ", {}, clear=True):
                    self.assertEqual(server.ServerSettings.from_environment(self.runtime).checkpoint, "int4")

            # A100 choices omit FP8 while keeping NVFP4 (+ INT4 on SGLang) and all 4 ComfyUI checkpoints.
            with patch.dict("os.environ", {"H3_GPU_PROFILE": "a100"}):
                self.assertEqual([v for _l, v in d3_config.native_model_choices()], ["nvfp4"])
                self.assertEqual([v for _l, v in d3_config.sglang_model_choices()], ["nvfp4", "int4"])
                self.assertEqual(len(d3_config.comfy_model_choices()), 4)
                with self.assertRaisesRegex(H3Error, "SM89\\+"):
                    d3_config.validate_drama3_settings(
                        d3_config.Drama3GlobalSettings(backend="sglang", sglang_checkpoint="fp8")
                    )

            # UI update preserves each backend's model and stops SGLang when leaving SGLang.
            with patch.object(d3_config, "JOBS", jobs), patch.object(server, "stop_all") as stop_sglang:
                d3_config.save_drama3_settings(d3_config.Drama3GlobalSettings(
                    backend="sglang", sglang_checkpoint="int4", comfy_model="drama3_comfy_w4a8",
                ), store=store)
                model_upd, experts_upd, status = application.update_drama3_settings("comfyui", "int4", "in VRAM")
                stop_sglang.assert_called_once()
                self.assertEqual(model_upd["value"], "drama3_comfy_w4a8")
                self.assertTrue(experts_upd["visible"])
                self.assertIn("ComfyUI", status)
                model_back, experts_back, _ = application.update_drama3_settings(
                    "sglang", "drama3_comfy_w4a8", "in VRAM"
                )
                self.assertEqual(model_back["value"], "int4")
                self.assertFalse(experts_back["visible"])

            # release_for_job releases SGLang when active Drama 3 backend is ComfyUI.
            with patch.object(d3_config, "JOBS", jobs), patch.object(server, "release_all") as release:
                d3_config.save_drama3_settings(d3_config.Drama3GlobalSettings(backend="sglang"), store=store)
                server.release_for_job("drama3")
                release.assert_not_called()
                d3_config.save_drama3_settings(d3_config.Drama3GlobalSettings(backend="comfyui"), store=store)
                server.release_for_job("drama3")
                release.assert_called_once()
        finally:
            jobs.close()


if __name__ == "__main__":
    unittest.main()

